from __future__ import print_function
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
import copy
import torch
import torch.nn as nn
import numpy as np
import random
import os
import math
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.autograd import Variable
from models import *
from models.decoder import decodernw
from utils import *
from utils.denoising_utils import *
from utils.common_utils import *

from skimage.restoration import denoise_nl_means

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
dtype = torch.cuda.FloatTensor


def sigmoid(x):
  return 1 / (1 + math.exp(-x))


def gumbel_softmax_multi(logits, temperature=0.2):
    # Add a column for 1-p1-p2, clamped to prevent log(0)
    logits = torch.cat(
        (logits, 1 - logits.sum(dim=1, keepdim=True).clamp(min=1e-20, max=1-1e-20)), dim=1)

    # Gumbel noise; explicitly without gradients, clamped to prevent log(0)
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(
        logits).clamp(min=1e-20, max=1-1e-20))).requires_grad_(False)

    # Logits; clamped to prevent log(0)
    y = (torch.log(logits.clamp(min=1e-20, max=1-1e-20)) +
         gumbel_noise) / temperature

    # Softmax output
    softmax_output = F.softmax(y, dim=-1)

    return softmax_output


def soft_quantize(logits, q, temperature=0.2):
    soft_samples = gumbel_softmax_multi(logits, temperature)
    with torch.no_grad():
        quant_values = [torch.tensor([1 - i / (q - 1)])
                        for i in range(q - 1)] + [torch.tensor([0.0])]
        quant_values = torch.cat(quant_values).to(logits.device)
    quantized_output = torch.sum(soft_samples * quant_values, dim=-1)
    return quantized_output


def quant_initialization(model, prior_sigma, q=3):
    device = next(model.parameters()).device

    w0, num_params = [], 0
    for layer, param in enumerate(model.parameters()):
        w0.append(param.data.view(-1).detach().clone())
    w0 = torch.cat(w0)
    p = nn.Parameter(inverse_sigmoid(
        1/q)*torch.ones([q-1, w0.size(0)]).to(device), requires_grad=True)
    prior = sigmoid(prior_sigma)
    return w0, p, prior


def learn_quantization_probabilities_dip(model, net_input, img_var, noise_var, num_steps, lr, q=3, kl=1e-5, prior_sigma=torch.tensor(0.0), sparsity=0.5, show_every=1000):
    """
    Args:
        model (nn.Module): The PyTorch model to be quantized.
        net_input (torch.Tensor): The input tensor for the model.
        img_var (np.ndarray): The ground truth image as a NumPy array.
        noise_var (np.ndarray): The noisy image as a NumPy array.
        num_steps (int): The number of training steps.
        lr (float): The learning rate for the optimizer.
        ino (int): An identifier for the experiment.
        q (int, optional): The number of quantization levels. Defaults to 3.
        kl (float, optional): The weight for the KL divergence regularization term. Defaults to 1e-5.
        prior_sigma (torch.tensor, optional): The prior sigma value for the KL divergence. Defaults to torch.tensor(0.0).
        sparsity (float, optional): The target sparsity level (percentage of elements to keep active). Defaults to 0.5.
        show_every (int, optional): The frequency at which to print training statistics. Defaults to 1000.

    Returns:
        tuple: A tuple containing:
            torch.Tensor: The learned quantization probabilities (p).
            list: A list of quantization loss values recorded during training.
    """
    mse = torch.nn.MSELoss().type(dtype)
    img_var = np_to_torch(img_var).type(dtype)
    if len(img_var.shape)>4:
        img_var=img_var[0]

    noise_var = np_to_torch(noise_var).type(dtype)
    if len(noise_var.shape)>4:
        noise_var=noise_var[0]
        noise_var=noise_var.transpose(2,3).transpose(1,2)

    # Initialize quantization probabilities (p) and make sure they require gradients
    _, p, _ = quant_initialization(model, 1.0, q)
    p.requires_grad_(True)
    optimizer_p = torch.optim.Adam([p], lr=lr)
    prior = sigmoid(prior_sigma)

    all_logits = []
    quant_loss = []

    for epoch in range(num_steps):

        model_copy = copy.deepcopy(model)
        for param in model_copy.parameters():
            param.requires_grad = False

        optimizer_p.zero_grad()
        k = 0
        for i, param in enumerate(model_copy.parameters()):
            t = len(param.view(-1))
            logits = p[:, k:(k+t)].t()
            quantized_weights = soft_quantize(
                torch.sigmoid(logits), q, temperature=0.2)
            param.mul_(quantized_weights.view(param.data.shape))
            k += t

        # Forward pass after quantization
        output = model_copy(net_input)
        reg = (torch.sigmoid(p) * torch.log((torch.sigmoid(p)+1e-6)/prior) +
               (1-torch.sigmoid(p)) * torch.log((1-torch.sigmoid(p)+1e-6)/(1-prior))).sum()

        # Compute loss based on the dissimilarity between quantized model output and noisy image
        quantization_loss = mse(output, noise_var) + kl*reg
        quantization_loss.backward()
        optimizer_p.step()

        # Update quantization probabilities using gradient descent
        with torch.no_grad():
            if epoch % show_every == 0:
                print("epoch: ", epoch, "quantization_loss: ",
                      quantization_loss.item())
                quant_loss.append(quantization_loss.item())
                print("p mean is:", p.mean())

        if epoch == num_steps - 1:
            logits_flat = torch.sigmoid(p).view(-1).cpu().detach().numpy()
            all_logits.extend(logits_flat)

    #os.makedirs(f'histogram_centeredl1_{ino}', exist_ok=True)

    # Plot a histogram for all the quantized weights
    #plt.hist(all_logits, bins=50, alpha=0.5, label='All Layers')
    #plt.title(f'Distribution of p for sparsity level {sparsity}')
    #plt.xlabel('Value of p')
    #plt.ylabel('Frequency')
    #plt.savefig(f'histogram_centeredl1_{ino}/all_layers_histogram_q_{ino}_{sparsity}_{kl}.png')
    #plt.clf()

    return p, quant_loss


def draw_one_mask(logits, model, net_input):
    k = 0
    for i, param in enumerate(model.parameters()):
        t = len(param.view(-1))
        log = logits[:, k:(k+t)].t()
        quantized_weights = soft_quantize(
            torch.sigmoid(log), q=2, temperature=0.2)
        param.data = param.data * quantized_weights.view(param.data.shape)
        k += t
    output = model(net_input)
    return output


def draw_multiple_masks(logits, model, net_input, num_masks=10):
    hard_quantized_images = []

    for _ in range(num_masks):
        k = 0
        for i, param in enumerate(model.parameters()):
            t = len(param.view(-1))
            log = logits[:, k:(k+t)].t()
            quantized_weights = soft_quantize(
                torch.sigmoid(log), q=2, temperature=0.2)
            param.data = param.data * quantized_weights.view(param.data.shape)
            k += t
        output = model(net_input)
        hard_quantized_images.append(output)

    average_output = torch.mean(torch.stack(hard_quantized_images), dim=0)
    return average_output


def deterministic_rounding(model, net_input):
    print_nonzeros(model)
    output = model(net_input)
    return output


def make_mask_with_sparsity(logits, sparsity=0.05):
    """Creates a mask for enforcing sparsity based on a thresholding strategy.

    This function generates a binary mask from a provided tensor (logits) to enforce a desired sparsity level.
    Elements in the logits tensor with values exceeding a threshold are set to 1 (active),
    and the remaining elements are set to 0 (inactive).

    Args:
        logits (torch.Tensor): The input tensor used to generate the mask.
        sparsity (float, optional): The target sparsity level (percentage of elements to keep active). Defaults to 0.05 (5%).

    Returns:
        torch.Tensor: The generated sparse mask (same size as the input logits).
    """
    num_elements = logits.numel()
    num_to_keep = int(sparsity * num_elements)
    print(f"Number of elements to keep: {num_to_keep}")

    # Get the threshold and top elements
    values, indices = torch.topk(logits.view(-1), num_to_keep, largest=True)
    threshold = values.min()
    print(f"Threshold value: {threshold}")

    # Identify elements equal to the threshold
    equal_to_threshold = logits.view(-1) == threshold
    num_equal_elements = equal_to_threshold.sum().item()
    print(f"Number of elements equal to threshold: {num_equal_elements}")

    # Calculate the number of elements to randomly select among equals
    num_to_randomly_select = int(max(
        0, num_to_keep - (values > threshold).sum().item()))
    print(f"Number of elements to randomly select: {num_to_randomly_select}")

    if num_to_randomly_select and num_equal_elements > num_to_randomly_select:
        print("Warning: Random selection among elements equal to the threshold is being performed to maintain sparsity.")
        equal_indices = torch.where(equal_to_threshold)[0].tolist()
        selected_indices = random.sample(equal_indices, num_to_randomly_select)
        equal_to_threshold[:] = 0  # Reset all equal elements to zero
        equal_to_threshold[selected_indices] = 1  # Set selected indices to one

    # Create sparse mask
    sparse_mask = (logits.view(-1) > threshold) | equal_to_threshold
    # sparse_mask_prob = mask_prob.view(-1) * sparse_mask
    # hard_quant = torch.round(sparse_mask_prob)

    actual_sparsity = (sparse_mask == 1).float().sum().item() / num_elements
    print(f"Actual sparsity achieved: {actual_sparsity}")

    return sparse_mask


def mask_network(mask, model):
    # Ensure mask and model are on the same device
    device = next(model.parameters()).device
    mask = mask.to(device)

    k = 0
    for param in model.parameters():
        t = len(param.view(-1))
        param.data = param.data * mask[k:(k + t)].view(param.data.shape)
        k += t

    return model


def train_sparse(masked_model, net_input, mask, img_var, noise_var, learning_rate=0.01, max_step=40000, show_every=200, lr_step=100000, lr_gamma=0.1, device=None):
    """Trains a sparse model using masked backpropagation.

    This function trains a PyTorch model with sparsity enforced by a provided mask.
    During backpropagation, gradients are only updated for parameters corresponding to
    non-zero elements in the mask.

    Args:
        masked_model (nn.Module): The sparse model to be trained.
        net_input (torch.Tensor): The input tensor for the model.
        mask (torch.Tensor): The mask tensor defining sparsity (1 for active elements, 0 for inactive).
        img_var (np.ndarray): The ground truth image as a NumPy array.
        noise_var (np.ndarray): The noisy image as a NumPy array.
        learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.01.
        max_step (int, optional): The maximum number of training steps. Defaults to 40000.
        show_every (int, optional): The frequency at which to print training statistics (epoch, loss, PSNR). Defaults to 200.
        lr_step (int, optional): The step at which to decay the learning rate. Defaults to 100000.
        lr_gamma (float, optional): The learning rate decay factor. Defaults to 0.1.
        device (str, optional): The device to use for training (CPU or GPU). Defaults to None (determined automatically).

    Returns:
        tuple: A tuple containing:
            list: A list of PSNR values recorded during training.
            numpy.ndarray: The final output image (trained model's reconstruction).
    """
    # Setting the device for the model and tensors
    masked_model = masked_model.to(device)
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    net_input = net_input.to(device)
    mask = mask.to(device)

    mse = torch.nn.MSELoss().type(dtype)
    psnr_lists = []
    print_nonzeros(masked_model)
    # Define the optimizer
    optimizer = torch.optim.Adam(masked_model.parameters(), lr=learning_rate)

    # Forward pass to compute initial PSNR
    for epoch in range(max_step):
        optimizer.zero_grad()
        out = masked_model(net_input)

        total_loss = mse(out, noise_var)
        with torch.no_grad():
            if epoch == 0:
                print("total_loss is:", total_loss)

        total_loss.backward()

        # Adjust gradients according to the mask
        k = 0
        for param in masked_model.parameters():
            t = len(param.view(-1))
            param.grad.data = param.grad.data * \
                mask[k:(k+t)].view(param.grad.data.shape)
            k += t

        optimizer.step()

        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np, out_np)
            psnr_noisy = compare_psnr(noise_var.detach().cpu().numpy(), out_np)
            psnr_lists.append(psnr_gt)

            # Print epoch, loss and PSNR
            print("epoch: ", epoch, "loss: ", total_loss.item(),
                  "PSNR: ", psnr_gt, "PSNR_noisy: ", psnr_noisy)

    return psnr_lists, out_np

def add_noise(model,mask):
    param_noise_sigma = 2
    sgld_learning_rate = 0.01
    for n in [x for x in model.parameters() if len(x.size()) == 4]:
        noise = torch.randn(n.size())*param_noise_sigma*sgld_learning_rate
        noise = noise.type(dtype)
        n.data = n.data + noise
    # Adjust gradients according to the mask
    k = 0
    for param in model.parameters():
        t = len(param.view(-1))
        param.grad.data = param.grad.data * \
            mask[k:(k+t)].view(param.grad.data.shape)
        k += t

def train_sparse_sgld(masked_model, net_input, mask, img_var, noise_var, learning_rate=0.01, max_step=40000, show_every=200, lr_step=100000, lr_gamma=0.1, device=None):
    """Trains a sparse model using masked backpropagation with sgld.

    This function trains a PyTorch model with sparsity enforced by a provided mask.
    During backpropagation, gradients are only updated for parameters corresponding to
    non-zero elements in the mask.

    Args:
        masked_model (nn.Module): The sparse model to be trained.
        net_input (torch.Tensor): The input tensor for the model.
        mask (torch.Tensor): The mask tensor defining sparsity (1 for active elements, 0 for inactive).
        img_var (np.ndarray): The ground truth image as a NumPy array.
        noise_var (np.ndarray): The noisy image as a NumPy array.
        learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.01.
        max_step (int, optional): The maximum number of training steps. Defaults to 40000.
        show_every (int, optional): The frequency at which to print training statistics (epoch, loss, PSNR). Defaults to 200.
        lr_step (int, optional): The step at which to decay the learning rate. Defaults to 100000.
        lr_gamma (float, optional): The learning rate decay factor. Defaults to 0.1.
        device (str, optional): The device to use for training (CPU or GPU). Defaults to None (determined automatically).

    Returns:
        tuple: A tuple containing:
            list: A list of PSNR values recorded during training.
            numpy.ndarray: The final output image (trained model's reconstruction).
    """
    # Setting the device for the model and tensors
    masked_model = masked_model.to(device)
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    net_input = net_input.to(device)
    mask = mask.to(device)

    mse = torch.nn.MSELoss().type(dtype)
    psnr_lists = []
    print_nonzeros(masked_model)
    # Define the optimizer
    optimizer = torch.optim.Adam(masked_model.parameters(), lr=learning_rate)

    # Forward pass to compute initial PSNR
    for epoch in range(max_step):
        optimizer.zero_grad()
        out = masked_model(net_input)

        total_loss = mse(out, noise_var)
        with torch.no_grad():
            if epoch == 0:
                print("total_loss is:", total_loss)

        total_loss.backward()

        # Adjust gradients according to the mask
        k = 0
        for param in masked_model.parameters():
            t = len(param.view(-1))
            param.grad.data = param.grad.data * \
                mask[k:(k+t)].view(param.grad.data.shape)
            k += t

        optimizer.step()
        add_noise(masked_model,mask)


        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np, out_np)
            psnr_noisy = compare_psnr(noise_var.detach().cpu().numpy(), out_np)
            psnr_lists.append(psnr_gt)

            # Print epoch, loss and PSNR
            print("epoch: ", epoch, "loss: ", total_loss.item(),
                  "PSNR: ", psnr_gt, "PSNR_noisy: ", psnr_noisy)

    return psnr_lists, out_np

def train_sparse_sgld_2C(masked_model, net_input, mask, img_var, noise_var, learning_rate=0.01, max_step=40000, show_every=200, lr_step=100000, lr_gamma=0.1, device=None):
    """Trains a sparse model using masked backpropagation with sgld.

    This function trains a PyTorch model with sparsity enforced by a provided mask.
    During backpropagation, gradients are only updated for parameters corresponding to
    non-zero elements in the mask.

    Args:
        masked_model (nn.Module): The sparse model to be trained.
        net_input (torch.Tensor): The input tensor for the model.
        mask (torch.Tensor): The mask tensor defining sparsity (1 for active elements, 0 for inactive).
        img_var (np.ndarray): The ground truth image as a NumPy array.
        noise_var (np.ndarray): The noisy image as a NumPy array.
        learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.01.
        max_step (int, optional): The maximum number of training steps. Defaults to 40000.
        show_every (int, optional): The frequency at which to print training statistics (epoch, loss, PSNR). Defaults to 200.
        lr_step (int, optional): The step at which to decay the learning rate. Defaults to 100000.
        lr_gamma (float, optional): The learning rate decay factor. Defaults to 0.1.
        device (str, optional): The device to use for training (CPU or GPU). Defaults to None (determined automatically).

    Returns:
        tuple: A tuple containing:
            list: A list of PSNR values recorded during training.
            numpy.ndarray: The final output image (trained model's reconstruction).
    """
    # Setting the device for the model and tensors
    masked_model = masked_model.to(device)
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    net_input = net_input.to(device)
    mask = mask.to(device)

    mse = torch.nn.MSELoss().type(dtype)
    psnr_lists = []
    print_nonzeros(masked_model)
    # Define the optimizer
    optimizer = torch.optim.Adam(masked_model.parameters(), lr=learning_rate)

    # Forward pass to compute initial PSNR
    for epoch in range(max_step):
        optimizer.zero_grad()
        out = masked_model(net_input)

        total_loss = mse(out.squeeze(), noise_var.squeeze().transpose(2,1).transpose(1,0))
        with torch.no_grad():
            if epoch == 0:
                print("total_loss is:", total_loss)

        total_loss.backward()

        # Adjust gradients according to the mask
        k = 0
        for param in masked_model.parameters():
            t = len(param.view(-1))
            param.grad.data = param.grad.data * \
                mask[k:(k+t)].view(param.grad.data.shape)
            k += t

        optimizer.step()
        add_noise(masked_model,mask)


        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np.squeeze().transpose(2,0,1), out_np.squeeze())
            psnr_noisy = compare_psnr(noise_var.squeeze().detach().cpu().numpy().transpose(2,0,1), out_np.squeeze())
            psnr_lists.append(psnr_gt)

            # Print epoch, loss and PSNR
            print("epoch: ", epoch, "loss: ", total_loss.item(),
                  "PSNR: ", psnr_gt, "PSNR_noisy: ", psnr_noisy)

    return psnr_lists, out_np

def train_sparse_RED_TV(masked_model, net_input, mask, img_var, noise_var, learning_rate=0.01, max_step=40000, show_every=200, lr_step=100000, lr_gamma=0.1, device=None):
    """Trains a sparse model using masked backpropagation plus TV RED.

    This function trains a PyTorch model with sparsity enforced by a provided mask.
    During backpropagation, gradients are only updated for parameters corresponding to
    non-zero elements in the mask.

    Args:
        masked_model (nn.Module): The sparse model to be trained.
        net_input (torch.Tensor): The input tensor for the model.
        mask (torch.Tensor): The mask tensor defining sparsity (1 for active elements, 0 for inactive).
        img_var (np.ndarray): The ground truth image as a NumPy array.
        noise_var (np.ndarray): The noisy image as a NumPy array.
        learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.01.
        max_step (int, optional): The maximum number of training steps. Defaults to 40000.
        show_every (int, optional): The frequency at which to print training statistics (epoch, loss, PSNR). Defaults to 200.
        lr_step (int, optional): The step at which to decay the learning rate. Defaults to 100000.
        lr_gamma (float, optional): The learning rate decay factor. Defaults to 0.1.
        device (str, optional): The device to use for training (CPU or GPU). Defaults to None (determined automatically).

    Returns:
        tuple: A tuple containing:
            list: A list of PSNR values recorded during training.
            numpy.ndarray: The final output image (trained model's reconstruction).
    """
    # Setting the device for the model and tensors
    masked_model = masked_model.to(device)
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    net_input = net_input.to(device)
    mask = mask.to(device)

    mse = torch.nn.MSELoss().type(dtype)
    psnr_lists = []
    print_nonzeros(masked_model)
    # Define the optimizer
    optimizer = torch.optim.Adam(masked_model.parameters(), lr=learning_rate)
    
    # 这里是RED的参数
    swap_iter = max_step
    update_iter = 10
    mu = 0.5
    beta = 0.5
    sigma_f = 3
    LR_x = 1  # this is None befor
    threshold = 20
    threshold_step = 0.01
    increase_reg = 0.03

    x = noise_var.detach().clone().cpu().numpy()
    u = np.zeros_like(x)
    f_x, avg = x.copy(), np.rint(noise_var.detach().clone().cpu().numpy())

    # Forward pass to compute initial PSNR
    for epoch in range(max_step):
        optimizer.zero_grad()
        out = masked_model(net_input)

        # 这是原始的训练
        total_loss = mse(out, noise_var)
        # 这是调整后增加RED的训练
        loss_y = mse(out, noise_var)
        loss_x = mse(out, np_to_torch(x - u).type(dtype))
        total_loss = loss_y + mu * loss_x

        with torch.no_grad():
            if epoch == 0:
                print("total_loss is:", total_loss)

        total_loss.backward()
        out_np = out.detach().cpu().numpy()[0]

        # Adjust gradients according to the mask
        k = 0
        for param in masked_model.parameters():
            t = len(param.view(-1))
            param.grad.data = param.grad.data * \
                mask[k:(k+t)].view(param.grad.data.shape)
            k += t

        optimizer.step()

        # 这里开始调整x，这是RED的要求
        if epoch % update_iter == 0:  # the denoiser work in parallel
            f_x = non_local_means(x.copy(), sigma_f)            

        if epoch < swap_iter:
            x = 1 / (beta + mu) * (beta * f_x + mu * (out_np + u))
        else:
            x = x - LR_x * (beta * (x - f_x) + mu * (x - out_np - u))
        np.clip(x, 0, 1, out=x)  # making sure that image is in bounds

        # step 3, update u
        u = u + out_np - x

        # Averaging:
        avg = avg * .99 + out_np * .01

        psrn_noisy = compare_psnr(noise_var.detach().cpu().numpy()[0], out.detach().cpu().numpy()[0])
        if psrn_noisy > threshold:
            mu = mu + increase_reg
            beta = beta + increase_reg
            threshold += threshold_step

        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np, out_np)
            psnr_noisy = compare_psnr(noise_var.detach().cpu().numpy(), out_np)
            psnr_lists.append(psnr_gt)

            # Print epoch, loss and PSNR
            print("epoch: ", epoch, "loss: ", total_loss.item(),
                  "PSNR: ", psnr_gt, "PSNR_noisy: ", psnr_noisy)

    return psnr_lists, out_np

def train_sparse_RED_TV_2C(masked_model, net_input, mask, img_var, noise_var, learning_rate=0.01, max_step=40000, show_every=200, lr_step=100000, lr_gamma=0.1, device=None):
    """Trains a sparse model using masked backpropagation plus TV RED for 2C.

    This function trains a PyTorch model with sparsity enforced by a provided mask.
    During backpropagation, gradients are only updated for parameters corresponding to
    non-zero elements in the mask.

    Args:
        masked_model (nn.Module): The sparse model to be trained.
        net_input (torch.Tensor): The input tensor for the model.
        mask (torch.Tensor): The mask tensor defining sparsity (1 for active elements, 0 for inactive).
        img_var (np.ndarray): The ground truth image as a NumPy array.
        noise_var (np.ndarray): The noisy image as a NumPy array.
        learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.01.
        max_step (int, optional): The maximum number of training steps. Defaults to 40000.
        show_every (int, optional): The frequency at which to print training statistics (epoch, loss, PSNR). Defaults to 200.
        lr_step (int, optional): The step at which to decay the learning rate. Defaults to 100000.
        lr_gamma (float, optional): The learning rate decay factor. Defaults to 0.1.
        device (str, optional): The device to use for training (CPU or GPU). Defaults to None (determined automatically).

    Returns:
        tuple: A tuple containing:
            list: A list of PSNR values recorded during training.
            numpy.ndarray: The final output image (trained model's reconstruction).
    """
    # Setting the device for the model and tensors
    masked_model = masked_model.to(device)
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    net_input = net_input.to(device)
    mask = mask.to(device)

    mse = torch.nn.MSELoss().type(dtype)
    psnr_lists = []
    print_nonzeros(masked_model)
    # Define the optimizer
    optimizer = torch.optim.Adam(masked_model.parameters(), lr=learning_rate)
    
    # 这里是RED的参数
    swap_iter = max_step
    update_iter = 10
    mu = 0.5
    beta = 0.5
    sigma_f = 3
    LR_x = 1  # this is None befor
    threshold = 20
    threshold_step = 0.01
    increase_reg = 0.03

    x = noise_var.squeeze().transpose(2,1).transpose(0,1).detach().clone().cpu().numpy()
    u = np.zeros_like(x)
    f_x, avg = x.copy(), np.rint(noise_var.squeeze().transpose(2,1).transpose(0,1).detach().clone().cpu().numpy())

    # Forward pass to compute initial PSNR
    for epoch in range(max_step):
        optimizer.zero_grad()
        out = masked_model(net_input)

        # 这是原始的训练
        total_loss = mse(out.squeeze(), noise_var.squeeze().transpose(2,1).transpose(0,1))
        # 这是调整后增加RED的训练
        loss_y = mse(out.squeeze(), noise_var.squeeze().transpose(2,1).transpose(0,1))
        loss_x = mse(out.squeeze(), np_to_torch(x - u).type(dtype).squeeze())
        total_loss = loss_y + mu * loss_x

        with torch.no_grad():
            if epoch == 0:
                print("total_loss is:", total_loss)

        total_loss.backward()
        out_np = out.detach().cpu().numpy()[0]

        # Adjust gradients according to the mask
        k = 0
        for param in masked_model.parameters():
            t = len(param.view(-1))
            param.grad.data = param.grad.data * \
                mask[k:(k+t)].view(param.grad.data.shape)
            k += t

        optimizer.step()

        # 这里开始调整x，这是RED的要求
        if epoch % update_iter == 0:  # the denoiser work in parallel
            f_x = non_local_means_2C(x.copy(), sigma_f)            

        if epoch < swap_iter:
            x = 1 / (beta + mu) * (beta * f_x + mu * (out_np + u))
        else:
            x = x - LR_x * (beta * (x - f_x) + mu * (x - out_np - u))
        np.clip(x, 0, 1, out=x)  # making sure that image is in bounds

        # step 3, update u
        u = u + out_np - x

        # Averaging:
        avg = avg * .99 + out_np * .01

        psrn_noisy = compare_psnr(noise_var.squeeze().detach().cpu().numpy().transpose(2,0,1), out.squeeze().detach().cpu().numpy())
        if psrn_noisy > threshold:
            mu = mu + increase_reg
            beta = beta + increase_reg
            threshold += threshold_step

        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np.squeeze().transpose(2,0,1), out_np.squeeze())
            psnr_noisy = compare_psnr(noise_var.squeeze().detach().cpu().numpy().transpose(2,0,1), out_np.squeeze())
            psnr_lists.append(psnr_gt)

            # Print epoch, loss and PSNR
            print("epoch: ", epoch, "loss: ", total_loss.item(),
                  "PSNR: ", psnr_gt, "PSNR_noisy: ", psnr_noisy)

    return psnr_lists, out_np

def non_local_means(noisy_np_img, sigma, fast_mode=True):
    """ get a numpy noisy image
        returns a denoised numpy image using Non-Local-Means
    """

    I = np.zeros((noisy_np_img.shape[1], noisy_np_img.shape[2], noisy_np_img.shape[3]), float)
    for m in range(0,noisy_np_img.shape[1]):        
        m_imgData = noisy_np_img
        NX = m_imgData.shape[2]
        NY = m_imgData.shape[3]
        ep2 = 1
        lamb = np.array(np.zeros((NX, NY)))
        lamb = lamb.astype(np.float64)
        dt = np.float64(0.1)

        I_t1 = m_imgData[0].astype(np.float64)
        I_tmp1 = m_imgData[0].astype(np.float64)  # 用来迭代的噪声图
        I_t = I_t1[m].astype(np.float64)
        I_tmp = I_tmp1[m].astype(np.float64)
        m_imgData1=m_imgData[0][m]
        #print(I_tmp.shape)
        for i in range(0, NY):# 一次迭代
            #print(i)
            for j in range(0, NX):
                iUp = i - 1
                iDown = i + 1
                jLeft = j - 1
                jRight = j + 1  # 边界处理
                if i == 0:
                    iUp = i
                if NY - 1 == i:
                    iDown = i
                if j == 0:
                    jLeft = j
                if NX - 1 == j:
                    jRight = j
                tmp_x = (I_t[i][jRight] - I_t[i][jLeft]) / 2.0
                tmp_y = (I_t[iUp][j] - I_t[iDown][j]) / 2.0
                tmp_xx = I_t[i][jRight] + I_t[i][jLeft] - 2 * I_t[i][j]
                tmp_yy = I_t[iDown][j] + I_t[iUp][j] - 2 * I_t[i][j]
                tmp_xy = (I_t[iDown][jRight] + I_t[iUp][jLeft] - I_t[iUp][jRight] - I_t[iDown][jLeft]) / 4.0
                tmp_num = tmp_yy * (tmp_x * tmp_x + ep2) + tmp_xx * (tmp_y * tmp_y + ep2) - 2 * tmp_x * tmp_y * tmp_xy
                tmp_den = np.power(tmp_x * tmp_x + tmp_y * tmp_y + ep2, 1.5)
                I_tmp[i][j] += dt * (tmp_num / tmp_den + (0.5+ lamb[i][j]) * (m_imgData1[i][j] - I_t[i][j]))
                    #print(j)
        #print(j)

        for i in range(0, NY):
                for j in range(0, NX):
                    I_t[i][j] = I_tmp[i][j]# 迭代结束0
    #print(I_t)
    for i in range(noisy_np_img.shape[1]):
        I[i] = I[i] + I_t
    #print(I)
    noisy_np_img = I.copy()
    sigma = sigma / 255.
    h = 0.6 * sigma if fast_mode else 0.8 * sigma
    patch_kw = dict(h=h,                   # Cut-off distance, a higher h results in a smoother image
                    sigma=sigma,           # sigma provided
                    fast_mode=fast_mode,   # If True, a fast version is used. If False, the original version is used.
                    patch_size=5,          # 5x5 patches (Size of patches used for denoising.)
                    patch_distance=6)      # 13x13 search area
                    
    denoised_img = []
    n_channels = noisy_np_img.shape[0]
    for c in range(n_channels):
        denoise_fast = denoise_nl_means(noisy_np_img[c, :, :], **patch_kw)
        denoised_img += [denoise_fast]
    return np.array(denoised_img, dtype=np.float32)

def non_local_means_2C(noisy_np_img, sigma, fast_mode=True):
    """ get a numpy noisy image
        returns a denoised numpy image using Non-Local-Means
    """
    if len(noisy_np_img.shape)>3:
        noisy_np_img=noisy_np_img[0].transpose(0,3,1,2)
        I = np.zeros((noisy_np_img.shape[1], noisy_np_img.shape[2], noisy_np_img.shape[3]), float)
    else:
        I = np.zeros((noisy_np_img.shape[0], noisy_np_img.shape[1], noisy_np_img.shape[2]), float)

    for m in range(0,noisy_np_img.shape[0]):        
        m_imgData = noisy_np_img
        NX = m_imgData.shape[1]
        NY = m_imgData.shape[2]
        ep2 = 1
        lamb = np.array(np.zeros((NX, NY)))
        lamb = lamb.astype(np.float64)
        dt = np.float64(0.1)

        I_t1 = m_imgData.astype(np.float64)
        I_tmp1 = m_imgData.astype(np.float64)  # 用来迭代的噪声图
        I_t = I_t1[m].astype(np.float64)
        I_tmp = I_tmp1[m].astype(np.float64)
        m_imgData1=m_imgData[m]
        #print(I_tmp.shape)
        for i in range(0, NY):# 一次迭代
            #print(i)
            for j in range(0, NX):
                iUp = i - 1
                iDown = i + 1
                jLeft = j - 1
                jRight = j + 1  # 边界处理
                if i == 0:
                    iUp = i
                if NY - 1 == i:
                    iDown = i
                if j == 0:
                    jLeft = j
                if NX - 1 == j:
                    jRight = j
                tmp_x = (I_t[i][jRight] - I_t[i][jLeft]) / 2.0
                tmp_y = (I_t[iUp][j] - I_t[iDown][j]) / 2.0
                tmp_xx = I_t[i][jRight] + I_t[i][jLeft] - 2 * I_t[i][j]
                tmp_yy = I_t[iDown][j] + I_t[iUp][j] - 2 * I_t[i][j]
                tmp_xy = (I_t[iDown][jRight] + I_t[iUp][jLeft] - I_t[iUp][jRight] - I_t[iDown][jLeft]) / 4.0
                tmp_num = tmp_yy * (tmp_x * tmp_x + ep2) + tmp_xx * (tmp_y * tmp_y + ep2) - 2 * tmp_x * tmp_y * tmp_xy
                tmp_den = np.power(tmp_x * tmp_x + tmp_y * tmp_y + ep2, 1.5)
                I_tmp[i][j] += dt * (tmp_num / tmp_den + (0.5+ lamb[i][j]) * (m_imgData1[i][j] - I_t[i][j]))
                    #print(j)
        #print(j)

        for i in range(0, NY):
                for j in range(0, NX):
                    I_t[i][j] = I_tmp[i][j]# 迭代结束0
    #print(I_t)
    for i in range(noisy_np_img.shape[0]):
        I[i] = I[i] + I_t
    #print(I)
    noisy_np_img = I.copy()
    sigma = sigma / 255.
    h = 0.6 * sigma if fast_mode else 0.8 * sigma
    patch_kw = dict(h=h,                   # Cut-off distance, a higher h results in a smoother image
                    sigma=sigma,           # sigma provided
                    fast_mode=fast_mode,   # If True, a fast version is used. If False, the original version is used.
                    patch_size=5,          # 5x5 patches (Size of patches used for denoising.)
                    patch_distance=6)      # 13x13 search area
                    
    denoised_img = []
    n_channels = noisy_np_img.shape[0]
    for c in range(n_channels):
        denoise_fast = denoise_nl_means(noisy_np_img[c, :, :], **patch_kw)
        denoised_img += [denoise_fast]
    return np.array(denoised_img, dtype=np.float32)


def train_dense(net, net_input,  img_var, noise_var, learning_rate=1e-3, max_step=40000, show_every=1000, lr_step=100000, lr_gamma=0.1, device='cuda:0'):
    # Setting the device for the model and tensors
    net = net.to(device)
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    net_input = net_input.to(device)

    mse = torch.nn.MSELoss().type(dtype)
    psnr_lists = []
    print_nonzeros(net)
    # Define the optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    # Forward pass to compute initial PSNR
    with torch.no_grad():
        initial_out = net(net_input)
        initial_psnr = compare_psnr(
            img_var.detach().cpu().numpy(), initial_out.detach().cpu().numpy())
        print("Initial PSNR of output image is: ", initial_psnr)

    for epoch in range(max_step):
        optimizer.zero_grad()
        out = net(net_input)
        total_loss = mse(out, noise_var)
        total_loss.backward()

        optimizer.step()

        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np, out_np)
            psnr_lists.append(psnr_gt)
            # print_nonzeros(masked_model)

            # Print epoch, loss and PSNR
            print("epoch: ", epoch, "loss: ",
                  total_loss.item(), "PSNR: ", psnr_gt)

    return psnr_lists, out_np


def train_deep_decoder(k, img_var, noise_var, learning_rate=0.01, max_step=40000, show_every=1000, device='cuda:1'):
    output_depth = img_var.shape[0]
    img_var = np_to_torch(img_var).type(dtype).to(device)
    noise_var = np_to_torch(noise_var).type(dtype).to(device)
    mse = torch.nn.MSELoss().type(dtype)
    num_channels = [128]*k
    totalupsample = 2**len(num_channels)
    width = int(img_var.shape[2]/totalupsample)
    height = int(img_var.shape[2]/totalupsample)
    shape = [1, num_channels[0], width, height]
    net_input = Variable(torch.zeros(shape))
    net_input.data.uniform_()
    net_input.data *= 1./10
    net_input = net_input.type(dtype)
    net = decodernw(output_depth, num_channels_up=num_channels,
                    upsample_first=True).type(dtype)
    # print total number of paramter in net
    s = sum([np.prod(list(p.size())) for p in net.parameters()])
    print('Number of params in decoder is: %d' % s)
    # Define the optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    psnr_lists = []
    for epoch in range(max_step):
        optimizer.zero_grad()
        out = net(net_input)
        total_loss = mse(out, noise_var)
        total_loss.backward()
        optimizer.step()
        if epoch % show_every == 0:
            # Calculating PSNR
            out_np = out.detach().cpu().numpy()
            img_np = img_var.detach().cpu().numpy()
            psnr_gt = compare_psnr(img_np, out_np)
            psnr_lists.append(psnr_gt)
            print("epoch: ", epoch, "loss: ",
                  total_loss.item(), "PSNR: ", psnr_gt)
    return psnr_lists, out_np


def print_nonzeros(model):
    """Prints the number of nonzero elements and pruning rate of a model's parameters.

    Args:
        model: PyTorch model to analyze.

    Returns:
        float: Percentage of nonzero parameters (rounded to 1 decimal place).
    """
    nonzero = total = 0
    for name, param in model.named_parameters():
        nz_count = int(torch.count_nonzero(param.data))
        total_params = param.data.numel()
        nonzero += nz_count
        total += total_params
        print(f'{name:20} | nonzeros = {nz_count:7} / {total_params:7} \
            ({100 * nz_count / total_params:6.2f}%) | total_pruned = {total_params - nz_count:7} | shape = {param.data.shape}')

    print(f'alive: {nonzero}, pruned : {total - nonzero}, total: {total}, \
          Compression rate : {total/nonzero:10.2f}x  ({100 * (total-nonzero) / total:6.2f}% pruned)')
    return (round((nonzero/total)*100, 1))


def inverse_sigmoid(x):
    return torch.log(torch.tensor(x) / torch.tensor(1 - x))


def load_image(train_folder, image_name, sigma):
    train_noisy_folder = f'{train_folder}/train_noisy_{sigma}'
    os.makedirs(train_noisy_folder, exist_ok=True)

    file_path = os.path.join(train_folder, f'{image_name}.png')
    filename = os.path.splitext(os.path.basename(file_path))[0]
    img_pil = Image.open(file_path)
    img_pil = resize_and_crop(img_pil, max(img_pil.size))  # 把图改成正方形
    img_np = pil_to_np(img_pil)
    img_noisy_np = np.clip(
        img_np + np.random.normal(scale=sigma, size=img_np.shape), 0, 1).astype(np.float32)

    img_noisy_pil = np_to_pil(img_noisy_np)
    img_noisy_pil.save(os.path.join(train_noisy_folder, filename + '.png'))

    noisy_psnr = compare_psnr(img_np, img_noisy_np)
    return img_np, img_noisy_np, noisy_psnr
