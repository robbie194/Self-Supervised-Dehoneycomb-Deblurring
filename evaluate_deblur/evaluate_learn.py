import torch
from piq import TRIQ

def deep_learning_based_quality(image_path):
    """利用 TRIQ 模型计算图像质量"""
    # 加载 TRIQ 模型
    model = TRIQ(pretrained=True).eval()

    # 加载并预处理图像
    from PIL import Image
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)

    # 计算图像质量得分
    with torch.no_grad():
        score = model(img_tensor)
    return score.item()

# 示例用法
if __name__ == "__main__":
    quality_score = deep_learning_based_quality("test_image.jpg")
    print(f"Image Quality Score: {quality_score:.4f}")
