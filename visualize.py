import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def visualize_from_pth(pth_path):
    # 1. redefine model architecture (must match training)
    model = nn.Sequential(
        nn.Linear(784, 1),
        nn.Sigmoid()
    )
    
    # 2. load the persisted state dict
    # Note: if your PyTorch version raises errors with weights_only=True, fall back to weights_only=False
    try:
        state_dict = torch.load(pth_path, weights_only=True)
    except:
        # if older PyTorch or error, try without weights_only flag
        state_dict = torch.load(pth_path, weights_only=False)
        
    model.load_state_dict(state_dict)
    model.eval() # 切换到预测模式
    
    # 3. extract weight w (shape [1, 784])
    # the linear layer is at index 0 in the Sequential
    w = model[0].weight.data.clone().cpu()
    
    # 4. reshape back to 28x28
    w_img = w.view(28, 28)
    
    # 5. visualize
    plt.figure(figsize=(10, 8))
    
    # color map RdBu_r:
    # red (positive) -> pixel contributes evidence for '4'
    # blue (negative) -> pixel contributes evidence for '9'
    # white (near zero) -> pixel not important
    v_max = torch.max(torch.abs(w_img)).item() # auto scale color range so 0 is centered
    im = plt.imshow(w_img, cmap='RdBu_r', vmin=-v_max, vmax=v_max)
    
    plt.colorbar(im, label='Weight Value')
    plt.title("Visualizing Logic Regression Weights (4 vs 9)\nfrom best_mnist_49_model.pth")
    plt.axis('off')
    
    # annotations
    plt.annotate("Evidence for '4'", xy=(0.05, 0.95), xycoords='axes fraction', color='red', fontsize=12)
    plt.annotate("Evidence for '9'", xy=(0.85, 0.95), xycoords='axes fraction', color='blue', fontsize=12)
    
    out_png = "weight_image.png"
    plt.savefig(out_png, bbox_inches='tight', dpi=150)
    print(f"Saved weight image to {out_png}")

# call the function
visualize_from_pth("best_mnist_49_model.pth")