
"""Industrial defect inspection app using Dinomaly and PatchCore.
Models are downloaded from Hugging Face when selected.
"""

from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch

from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from huggingface_hub import hf_hub_download


# =====================================================
# 1. CONFIGURATION
# =====================================================

REPO_ID = "allwinwneshwar/industrial-defect-anomaly-models"

MODEL_FILES = {
    "Dinomaly": "dinomaly_model.pt",
    "PatchCore": "patchcore_model.ckpt",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================================
# 2. BUILD DINOMALY MODEL
# =====================================================

def build_dinomaly(weights):

    from anomalib.models import Dinomaly

    # Detect encoder size
    width = next(
        v.shape[-1]
        for k, v in weights.items()
        if k.endswith("cls_token")
    )

    size = "small" if width == 384 else "base"

    model = Dinomaly(
        encoder_name=f"vit_{size}_patch14_reg4_dinov2",
        pre_processor=Dinomaly.configure_pre_processor(
            image_size=(392, 392),
            crop_size=392,
        ),
    )

    model.load_state_dict(weights)

    return model


# =====================================================
# 3. DOWNLOAD MODEL FROM HUGGING FACE
# =====================================================

@st.cache_data(show_spinner=False)
def download_model(model_name):

    filename = MODEL_FILES[model_name]

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
    )

    return model_path


# =====================================================
# 4. LOAD MODEL
# =====================================================

@st.cache_resource(max_entries=2, show_spinner="Loading model...")
def load_model(path, modified):

    """Returns model, kind, default_threshold, normalised."""

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    # Case 1: Anomalib torch export
    if (
        isinstance(data, dict)
        and isinstance(data.get("model"), torch.nn.Module)
    ):

        model = data["model"].to(DEVICE).eval()

        kind = (
            "patchcore"
            if "patchcore" in type(
                getattr(model, "model", model)
            ).__name__.lower()
            else "dinomaly"
        )

        return model, kind, 0.5, True

    # Case 2: Training checkpoint or saved weights
    weights = (
        data.get("state_dict")
        or data.get("weights")
        or data
    )

    is_patchcore = any(
        k.endswith("memory_bank")
        for k in weights
    )

    if is_patchcore:

        from anomalib.models import Patchcore

        if "state_dict" in data:

            model = Patchcore.load_from_checkpoint(
                path,
                map_location="cpu",
                weights_only=False,
            )

        else:

            model = Patchcore()
            model.load_state_dict(weights)

    else:

        model = build_dinomaly(weights)

    model = model.to(DEVICE).eval()

    # Check anomaly score normalization
    post = model.post_processor

    stats = [
        getattr(post, n, None)
        for n in (
            "image_min",
            "image_max",
            "_image_threshold",
        )
    ]

    normalised = (
        is_patchcore
        and all(
            s is not None and not torch.isnan(s).any()
            for s in stats
        )
    )

    if is_patchcore:

        return (
            model,
            "patchcore",
            0.5 if normalised else 30.0,
            normalised,
        )

    return (
        model,
        "dinomaly",
        float(data.get("threshold", 0.101)),
        False,
    )


# =====================================================
# 5. IMAGE PREDICTION
# =====================================================

@torch.no_grad()
def predict(model, normalised, image):

    x = to_tensor(image).unsqueeze(0).to(DEVICE)

    if normalised:

        out = model(x)

    else:

        out = model.model(
            model.pre_processor.transform(x)
        )

    score = float(
        out.pred_score.reshape(-1)[0]
    )

    anomaly_map = (
        out.anomaly_map
        .squeeze()
        .float()
        .cpu()
        .numpy()
    )

    return score, anomaly_map


# =====================================================
# 6. HEATMAP FITTING
# =====================================================

def fit_map(model, amap, size):

    """Place heatmap correctly, including centre cropping."""

    pre = getattr(model, "pre_processor", None)

    steps = getattr(
        getattr(pre, "transform", None),
        "transforms",
        [],
    )

    resize = next(
        (
            s.size
            for s in steps
            if type(s).__name__ == "Resize"
        ),
        None,
    )

    crop = next(
        (
            s.size
            for s in steps
            if type(s).__name__ == "CenterCrop"
        ),
        None,
    )

    heat = Image.fromarray(
        amap.astype(np.float32),
        mode="F",
    )

    if resize and crop and tuple(resize) != tuple(crop):

        rh, rw = (
            resize
            if len(resize) == 2
            else (resize[0], resize[0])
        )

        ch, cw = crop

        canvas = Image.new(
            "F",
            (rw, rh),
            0.0,
        )

        canvas.paste(
            heat.resize((cw, ch)),
            ((rw - cw) // 2, (rh - ch) // 2),
        )

        heat = canvas

    return np.array(
        heat.resize(size, Image.Resampling.BILINEAR)
    )


# =====================================================
# 7. HEATMAP OVERLAY
# =====================================================

def overlay(image, amap, vmax):

    colours = matplotlib.colormaps["jet"](
        np.clip(amap / vmax, 0, 1)
    )[..., :3]

    colours = Image.fromarray(
        (colours * 255).astype(np.uint8)
    )

    return Image.blend(
        image,
        colours,
        0.4,
    )


# =====================================================
# 8. SIDE-BY-SIDE IMAGE
# =====================================================

def side_by_side(left, right, gap=10):

    canvas = Image.new(
        "RGB",
        (left.width * 2 + gap, left.height),
        "white",
    )

    canvas.paste(left, (0, 0))

    canvas.paste(
        right,
        (left.width + gap, 0),
    )

    return canvas


# =====================================================
# 9. STREAMLIT INTERFACE
# =====================================================

st.set_page_config(
    page_title="Industrial Defect Inspection",
    page_icon="🔍",
    layout="wide",
)

st.title("Industrial Defect Inspection")

st.write(
    "Upload or capture an image to inspect industrial parts "
    "using deep learning anomaly detection models."
)

st.caption(
    f"Running on: {DEVICE.upper()}"
)


# =====================================================
# 10. MODEL SELECTION
# =====================================================

st.subheader("Select Detection Model")

chosen = st.selectbox(
    "Choose a model",
    list(MODEL_FILES.keys()),
)


# =====================================================
# 11. DOWNLOAD AND LOAD SELECTED MODEL
# =====================================================

try:

    with st.spinner(
        f"Downloading {chosen} model from Hugging Face..."
    ):

        model_path = download_model(chosen)

    with st.spinner(
        f"Loading {chosen} model..."
    ):

        model, kind, default_threshold, normalised = (
            load_model(
                model_path,
                Path(model_path).stat().st_mtime,
            )
        )

except Exception as error:

    st.error(
        f"Could not download or load {chosen} model."
    )

    st.exception(error)

    st.stop()


st.success(f"{chosen} model loaded successfully!")

st.caption(
    f"Model type: {kind.upper()} | Device: {DEVICE.upper()}"
)


# =====================================================
# 12. THRESHOLD SETTINGS
# =====================================================

st.subheader("Detection Settings")

threshold = st.number_input(
    "Threshold (score at or above this = DEFECT)",

    value=float(default_threshold),

    step=(
        0.001
        if default_threshold < 1
        else 1.0
    ),

    format="%.3f",

    key=f"threshold_{chosen}",
)


# =====================================================
# 13. IMAGE INPUT
# =====================================================

st.subheader("Upload or Capture Image")

source = st.radio(
    "Image source",
    [
        "Take / choose photo",
        "Live camera",
    ],
    horizontal=True,
)


if source == "Live camera":

    shot = st.camera_input(
        "Take a picture"
    )

else:

    shot = st.file_uploader(
        "Upload an industrial part image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
        ],
    )


# =====================================================
# 14. PREDICTION AND RESULTS
# =====================================================

if shot:

    image = ImageOps.exif_transpose(
        Image.open(shot)
    ).convert("RGB")

    image.thumbnail((1024, 1024))

    with st.spinner("Inspecting image..."):

        try:

            score, amap = predict(
                model,
                normalised,
                image,
            )

        except Exception as error:

            st.error("Prediction failed.")

            st.exception(error)

            st.stop()


    st.subheader("Inspection Result")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Anomaly Score",
            f"{score:.4f}",
        )

    with col2:

        st.metric(
            "Detection Threshold",
            f"{threshold:.4f}",
        )


    if score >= threshold:

        st.error(
            f"❌ DEFECT DETECTED | Score: {score:.3f}"
        )

    else:

        st.success(
            f"✅ GOOD / NORMAL | Score: {score:.3f}"
        )


    # =================================================
    # 15. ANOMALY HEATMAP
    # =================================================

    vmax = max(
        threshold * (
            3 if kind == "dinomaly" else 2
        ),
        1e-6,
    )

    fitted_map = fit_map(
        model,
        amap,
        image.size,
    )

    result = overlay(
        image,
        fitted_map,
        vmax,
    )


    # =================================================
    # 16. DISPLAY FINAL IMAGES
    # =================================================

    comparison = side_by_side(
        image,
        result,
    )

    st.subheader("Visual Inspection")

    st.image(
        comparison,
        caption="Original Image (Left) | Anomaly Heatmap (Right)",
        use_container_width=True,
    )

    st.caption(
        f"Selected model: {chosen} | "
        f"Prediction: {'DEFECT' if score >= threshold else 'GOOD'}"
    )

