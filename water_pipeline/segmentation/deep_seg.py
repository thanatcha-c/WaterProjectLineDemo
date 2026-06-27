import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_deep_model(model_path):
    """
    Load trained SegFormer model.
    On CPU-only environments (e.g. Render free tier), the model is converted
    to half precision (FP16) to roughly halve its RAM footprint.
    """
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=2,
        id2label={0: "background", 1: "water"},
        label2id={"background": 0, "water": 1},
        ignore_mismatched_sizes=True,
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model = model.to(DEVICE)
    model.eval()

    # Disable gradient tracking entirely - this is an inference-only model.
    for param in model.parameters():
        param.requires_grad = False

    if DEVICE == "cpu":
        # Halves the memory used to store the model's weights.
        # Trade-off: slightly lower numeric precision, and on some CPUs
        # half-precision ops can be a bit slower than float32.
        model = model.half()

    return model


val_transform = A.Compose([
    A.Resize(512, 512),
    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    ToTensorV2(),
])


def segment_water_deep(img, model, transform=val_transform, threshold=0.5, debug=False):
    """
    Water segmentation using trained SegFormer.
    img   : BGR image (cv2)
    return: full image mask (uint8 0/255)
    """
    image_np = img[:, :, ::-1]  # BGR -> RGB
    tensor = transform(
        image=image_np,
        mask=np.zeros(image_np.shape[:2], dtype=np.uint8),
    )
    tensor = tensor["image"].unsqueeze(0).to(DEVICE)

    if DEVICE == "cpu":
        # Must match the model's dtype (float16) set in load_deep_model.
        tensor = tensor.half()

    with torch.no_grad():
        logits = model(pixel_values=tensor).logits

        # Convert back to float32 before interpolate/softmax - some PyTorch
        # ops on CPU don't fully support float16, so this avoids dtype errors.
        logits = logits.float()

        logits_shape = tuple(logits.shape)
        logits = F.interpolate(
            logits,
            size=image_np.shape[:2],
            mode="bilinear",
            align_corners=False,
        )
        probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        mask = (probs > threshold).astype(np.uint8)

    full_mask = mask * 255

    if debug:
        return full_mask, {
            "probs": probs,
            "logits_shape": logits_shape,
            "threshold": threshold,
            "full_mask": full_mask,
        }
    return full_mask