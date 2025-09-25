from flask import Flask, request, render_template, redirect, url_for
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import inception_v3
from PIL import Image
import os

# =========================
# Flask app
# =========================
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"   # put uploads inside static for serving
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Classes (Italian → English)
# =========================
translation_dict = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel"
}
class_names = list(translation_dict.keys())  # keep Italian for model mapping

# =========================
# Load Model
# =========================
num_classes = len(class_names)
model = inception_v3(weights=None, aux_logits=False)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Load checkpoint, ignore AuxLogits keys
checkpoint = torch.load("models/best_inception.pth", map_location=device)
filtered_dict = {k: v for k, v in checkpoint.items() if not k.startswith("AuxLogits.")}
model.load_state_dict(filtered_dict)

model = model.to(device)
model.eval()
print("Model loaded successfully ✅")

# =========================
# Transform for input images
# =========================
transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =========================
# Routes
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            pred_class, prob = predict(filepath)
            return render_template("result.html",
                                   filename=file.filename,
                                   prediction=pred_class,
                                   probability=prob)
    return render_template("index.html")

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1).cpu().numpy()[0]
        _, predicted = torch.max(outputs, 1)
        predicted_class_it = class_names[predicted.item()]
        predicted_class_en = translation_dict[predicted_class_it]
        top_prob = float(probs[predicted.item()])

    return predicted_class_en, top_prob

# =========================
# Run Flask
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
