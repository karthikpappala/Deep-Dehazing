import os
import uuid
import numpy as np
from PIL import Image
from flask import Flask, render_template, request
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------------
# Load Model
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = smp.Unet(
    encoder_name="mit_b3",
    encoder_weights=None,
    in_channels=3,
    classes=3,
    activation="sigmoid"
)

checkpoint = torch.load("dehazing_model_weights.pth", map_location=device)

clean_state_dict = {}

for key, value in checkpoint.items():

    # Remove perceptual loss weights
    if key.startswith("perceptual_loss"):
        continue

    # Remove lightning prefix
    if key.startswith("model."):
        new_key = key.replace("model.", "")
        clean_state_dict[new_key] = value
    else:
        clean_state_dict[key] = value

model.load_state_dict(clean_state_dict, strict=True)
model.to(device)
model.eval()

print("Model loaded successfully.")


# -------------------------
# Image Processing
# -------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    img_np = np.array(image).astype(np.float32) / 255.0
    img_np = np.transpose(img_np, (2, 0, 1))  # HWC -> CHW
    tensor = torch.tensor(img_np).unsqueeze(0)
    return tensor


def postprocess_image(tensor):
    tensor = tensor.squeeze().detach().cpu().numpy()
    tensor = np.transpose(tensor, (1, 2, 0))
    tensor = np.clip(tensor * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(tensor)


def _to_web_path(path: str) -> str:
    return path.replace("\\", "/")


def save_image_to_uploads(img: Image.Image, prefix: str) -> str:
    filename = f"{prefix}_{uuid.uuid4().hex}.png"
    path = os.path.join(UPLOAD_FOLDER, filename)
    img.save(path)
    return _to_web_path(path)


def letterbox_to_square(img: Image.Image, size: int = 512):
    w, h = img.size
    if w == 0 or h == 0:
        return img, (0, 0, 0, 0), (w, h)

    scale = min(size / w, size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = img.resize((new_w, new_h), resample=Image.BICUBIC)

    pad_left = (size - new_w) // 2
    pad_right = size - new_w - pad_left
    pad_top = (size - new_h) // 2
    pad_bottom = size - new_h - pad_top

    return resized, (pad_left, pad_top, pad_right, pad_bottom), (w, h)


def _predict_tensor(x: torch.Tensor) -> torch.Tensor:
    _, _, h, w = x.shape
    pad_h32 = (32 - (h % 32)) % 32
    pad_w32 = (32 - (w % 32)) % 32
    if pad_h32 != 0 or pad_w32 != 0:
        x = F.pad(x, (0, pad_w32, 0, pad_h32), mode="reflect")

    with torch.inference_mode():
        y = model(x)

    if pad_h32 != 0 or pad_w32 != 0:
        y = y[:, :, :h, :w]
    return y


def tiled_dehaze(hazy_img: Image.Image, tile: int = 512, overlap: int = 64) -> Image.Image:
    hazy_img = hazy_img.convert("RGB")
    x = preprocess_image(hazy_img).to(device)
    _, _, H, W = x.shape

    stride = max(1, tile - overlap)
    out = torch.zeros((1, 3, H, W), device=device, dtype=x.dtype)
    acc = torch.zeros((1, 1, H, W), device=device, dtype=x.dtype)

    wy = torch.hann_window(tile, periodic=False, device=device, dtype=x.dtype)
    wx = torch.hann_window(tile, periodic=False, device=device, dtype=x.dtype)
    w2d = (wy[:, None] * wx[None, :]).clamp(min=1e-6)
    w2d = w2d[None, None, :, :]

    ys = list(range(0, max(H - tile, 0) + 1, stride))
    xs = list(range(0, max(W - tile, 0) + 1, stride))
    if len(ys) == 0:
        ys = [0]
    if len(xs) == 0:
        xs = [0]
    if ys[-1] != max(H - tile, 0):
        ys.append(max(H - tile, 0))
    if xs[-1] != max(W - tile, 0):
        xs.append(max(W - tile, 0))

    for y0 in ys:
        for x0 in xs:
            patch = x[:, :, y0:y0 + tile, x0:x0 + tile]

            ph = patch.shape[-2]
            pw = patch.shape[-1]
            if ph != tile or pw != tile:
                pad_bottom = tile - ph
                pad_right = tile - pw
                patch = F.pad(patch, (0, pad_right, 0, pad_bottom), mode="reflect")

            pred = _predict_tensor(patch)

            if ph != tile or pw != tile:
                pred = pred[:, :, :ph, :pw]

            w_local = w2d[:, :, :ph, :pw]
            out[:, :, y0:y0 + ph, x0:x0 + pw] += pred * w_local
            acc[:, :, y0:y0 + ph, x0:x0 + pw] += w_local

    out = out / acc.clamp(min=1e-6)
    return postprocess_image(out)


def run_dehaze_model(hazy_img: Image.Image) -> Image.Image:
    hazy_img = hazy_img.convert("RGB")
    w, h = hazy_img.size

    if max(w, h) >= 900:
        return tiled_dehaze(hazy_img, tile=512, overlap=96)

    x = preprocess_image(hazy_img).to(device)
    y = _predict_tensor(x)
    return postprocess_image(y)


def synthesize_haze(clean_img: Image.Image, A: float = 0.85, beta: float = 1.2) -> Image.Image:
    clean_img = clean_img.convert("RGB")
    x = np.array(clean_img).astype(np.float32) / 255.0
    h, w, _ = x.shape

    depth = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    depth = np.repeat(depth, w, axis=1)
    t = np.exp(-beta * depth)
    t = np.clip(t, 0.05, 1.0)
    t3 = np.repeat(t[:, :, None], 3, axis=2)

    haze = x * t3 + A * (1.0 - t3)
    haze = np.clip(haze * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(haze)


# -------------------------
# Metrics
# -------------------------

def calculate_metrics(pred, gt):

    pred_np = np.array(pred).astype(np.float32)
    gt_np = np.array(gt).astype(np.float32)

    if pred_np.shape != gt_np.shape:
        gt_np = np.array(gt.resize(pred.size))

    # PSNR
    mse = np.mean((gt_np - pred_np) ** 2)
    psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse != 0 else 100

    # SSIM (simple RGB average version)
    def ssim_channel(x, y):
        C1 = 6.5025
        C2 = 58.5225

        mu_x = x.mean()
        mu_y = y.mean()

        sigma_x = x.var()
        sigma_y = y.var()
        sigma_xy = ((x - mu_x) * (y - mu_y)).mean()

        return ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
            (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
        )

    ssim = np.mean([
        ssim_channel(gt_np[:, :, i], pred_np[:, :, i])
        for i in range(3)
    ])

    return round(psnr, 3), round(ssim, 4)


# -------------------------
# Routes
# -------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        s1_hazy=None,
        s1_output=None,
        s2_clean=None,
        s2_synth_hazy=None,
        s2_output=None,
        s3_gt=None,
        s3_hazy=None,
        s3_output=None,
        psnr=None,
        ssim=None,
    )


@app.route("/dehaze", methods=["POST"])
def dehaze_only():
    hazy_file = request.files.get("hazy")
    if not hazy_file:
        return index()

    hazy_img = Image.open(hazy_file).convert("RGB")
    out_img = run_dehaze_model(hazy_img)

    s1_hazy_path = save_image_to_uploads(hazy_img, "s1_hazy")
    s1_out_path = save_image_to_uploads(out_img, "s1_out")

    return render_template(
        "index.html",
        s1_hazy=s1_hazy_path,
        s1_output=s1_out_path,
        s2_clean=None,
        s2_synth_hazy=None,
        s2_output=None,
        s3_gt=None,
        s3_hazy=None,
        s3_output=None,
        psnr=None,
        ssim=None,
    )


@app.route("/synthetic", methods=["POST"])
def clean_to_synth_to_dehaze():
    clean_file = request.files.get("clean")
    if not clean_file:
        return index()

    clean_img = Image.open(clean_file).convert("RGB")
    synth_hazy_img = synthesize_haze(clean_img)
    out_img = run_dehaze_model(synth_hazy_img)

    s2_clean_path = save_image_to_uploads(clean_img, "s2_clean")
    s2_hazy_path = save_image_to_uploads(synth_hazy_img, "s2_synth_hazy")
    s2_out_path = save_image_to_uploads(out_img, "s2_out")

    return render_template(
        "index.html",
        s1_hazy=None,
        s1_output=None,
        s2_clean=s2_clean_path,
        s2_synth_hazy=s2_hazy_path,
        s2_output=s2_out_path,
        s3_gt=None,
        s3_hazy=None,
        s3_output=None,
        psnr=None,
        ssim=None,
    )


@app.route("/metrics", methods=["POST"])
def dehaze_with_metrics():
    gt_file = request.files.get("gt")
    hazy_file = request.files.get("hazy")
    if not gt_file or not hazy_file:
        return index()

    gt_img = Image.open(gt_file).convert("RGB")
    hazy_img = Image.open(hazy_file).convert("RGB")
    out_img = run_dehaze_model(hazy_img)
    psnr, ssim = calculate_metrics(out_img, gt_img)

    s3_gt_path = save_image_to_uploads(gt_img, "s3_gt")
    s3_hazy_path = save_image_to_uploads(hazy_img, "s3_hazy")
    s3_out_path = save_image_to_uploads(out_img, "s3_out")

    return render_template(
        "index.html",
        s1_hazy=None,
        s1_output=None,
        s2_clean=None,
        s2_synth_hazy=None,
        s2_output=None,
        s3_gt=s3_gt_path,
        s3_hazy=s3_hazy_path,
        s3_output=s3_out_path,
        psnr=psnr,
        ssim=ssim,
    )


if __name__ == "__main__":
    app.run(debug=True)