import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from lime import lime_image
from skimage.segmentation import mark_boundaries

# ---------------------- Streamlit Setup ----------------------
st.set_page_config(page_title="Pneumonia Confidence Viewer", layout="centered", initial_sidebar_state="auto")
st.title("🩺 Pneumonia Prediction Confidence")

# ---------------------- Model Load ----------------------
@st.cache_resource
def load_model():
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load("best_model.pth", map_location=torch.device("cpu")))
    model.eval()
    return model

model = load_model()
class_names = ['NORMAL', 'PNEUMONIA']

# ---------------------- Image Preprocessing ----------------------
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

# ---------------------- Grad-CAM Function ----------------------
def generate_gradcam(model, image_tensor, target_class):
    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    # Register hooks to final conv layer
    final_conv = model.layer4[1].conv2
    forward_handle = final_conv.register_forward_hook(forward_hook)
    backward_handle = final_conv.register_full_backward_hook(backward_hook)

    output = model(image_tensor)
    model.zero_grad()
    class_loss = output[0, target_class]
    class_loss.backward()

    # Remove hooks
    forward_handle.remove()
    backward_handle.remove()

    grads = gradients[0]
    acts = activations[0]
    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * acts, dim=1).squeeze()
    cam = torch.clamp(cam, min=0).numpy()
    cam = cv2.resize(cam, (224, 224))
    cam -= cam.min()
    cam /= cam.max() + 1e-8
    return cam

# ---------------------- LIME Function ----------------------
def lime_explanation(image, pred_class):
    def predict_fn(images):
        images = torch.tensor(images).permute(0, 3, 1, 2).float() / 255
        for i in range(3):
            images[:, i, :, :] = (images[:, i, :, :] - 0.485) / 0.229
        with torch.no_grad():
            return model(images).softmax(dim=1).detach().numpy()

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(np.array(image.resize((224, 224))), predict_fn, top_labels=2, hide_color=0)
    img_expl, mask = explanation.get_image_and_mask(label=pred_class, positive_only=True, hide_rest=False)
    return mark_boundaries(img_expl, mask)

# ---------------------- Streamlit Interface ----------------------
uploaded_file = st.file_uploader("📤 Upload a chest X-ray image", type=['jpg', 'jpeg', 'png'])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    input_tensor = preprocess_image(image)
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0][pred_class].item()

    st.image(image, caption="Uploaded Image", use_container_width=True)
    st.subheader(f"🧠 Prediction: {class_names[pred_class]}")
    st.metric(label="Confidence", value=f"{confidence*100:.2f}%")

    if class_names[pred_class] == "PNEUMONIA":
        # Show Grad-CAM heatmap
        cam = generate_gradcam(model, input_tensor, pred_class)
        orig_img_np = np.array(image.resize((224, 224)))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig_img_np, 0.6, heatmap, 0.4, 0)
        st.image(overlay, caption="🔍 Grad-CAM Heatmap", use_container_width=True)

        # Show LIME explanation
        lime_img = lime_explanation(image, pred_class)
        st.image(lime_img, caption="🧪 LIME Explanation", use_container_width=True)