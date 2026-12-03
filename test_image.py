import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 1. Load the checkpoint
checkpoint = torch.load('best_asl_mobilenet.pth', map_location='cpu')
classes = checkpoint['classes']

# 2. Recreate model architecture
model = models.mobilenet_v3_small(weights=None)
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, len(classes))

# 3. Load trained weights
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 4. Image Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 5. Point to any test image (e.g., D_test.jpg or provide full path)
image_path = "D_test.jpg"  # <-- Update this with the path to one of your test images

image = Image.open(image_path).convert('RGB')
input_tensor = transform(image).unsqueeze(0)

# 6. Predict
with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted_idx = torch.max(probabilities, 1)

predicted_label = classes[predicted_idx.item()]
print(f"==========================================")
print(f"Predicted Sign : {predicted_label}")
print(f"Confidence     : {confidence.item() * 100:.2f}%")
print(f"==========================================")