import io
import hashlib
import numpy as np
from PIL import Image
import streamlit as st

# ---------- Small helpers ----------
def _bytes_from_text(text: str) -> bytes:
    return text.encode("utf-8")

def _text_from_bytes(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")

def _keystream(n: int, password: str) -> np.ndarray:
    """Very light 'scramble': repeat SHA-256 digest to length n for XOR."""
    if not password:
        return np.zeros(n, dtype=np.uint8)
    seed = hashlib.sha256(password.encode("utf-8")).digest()
    reps = (n + len(seed) - 1) // len(seed)
    ks = (seed * reps)[:n]
    return np.frombuffer(ks, dtype=np.uint8)

def _ensure_rgb(image: Image.Image) -> Image.Image:
    if image.mode != "RGB":
        return image.convert("RGB")
    return image

def _pack_len(n: int) -> bytes:
    # Store payload length as 4 bytes (big-endian)
    return n.to_bytes(4, "big")

def _unpack_len(b: bytes) -> int:
    return int.from_bytes(b, "big")

# ---------- LSB core ----------
def hide_message(cover_img: Image.Image, message: str, password: str = "") -> Image.Image:
    """
    Embed message into the least significant bits of the image.
    We store: [4 bytes length][data-bytes-xor]
    """
    img = _ensure_rgb(cover_img)
    arr = np.array(img)  # H x W x 3, dtype=uint8
    h, w, c = arr.shape
    total_pixels = h * w * c

    data = _bytes_from_text(message)
    payload = _pack_len(len(data)) + data
    ks = _keystream(len(payload), password)
    payload = np.frombuffer(payload, dtype=np.uint8) ^ ks

    bitlen = len(payload) * 8
    if bitlen > total_pixels:
        raise ValueError(f"Message too large. Capacity={total_pixels//8} bytes, need={len(payload)} bytes.")

    flat = arr.flatten()
    # write each bit into LSB
    bits = np.unpackbits(payload)
    flat[:bitlen] = (flat[:bitlen] & 0xFE) | bits
    stego = flat.reshape(arr.shape)
    return Image.fromarray(stego)

def reveal_message(stego_img: Image.Image, password: str = "") -> str:
    img = _ensure_rgb(stego_img)
    arr = np.array(img)
    flat = arr.flatten()

    # first 32 bits (4 bytes) are length (after XOR)
    len_bits = flat[:32] & 1
    length_encrypted = np.packbits(len_bits).tobytes()
    length = _unpack_len(bytes(np.frombuffer(length_encrypted, dtype=np.uint8) ^ _keystream(4, password)))

    if length <= 0 or length > (len(flat) // 8) - 4:
        raise ValueError("No valid hidden message found (length header invalid).")

    data_bits = (flat[32:32 + length * 8] & 1)
    data_encrypted = np.packbits(data_bits).tobytes()
    data = bytes(np.frombuffer(data_encrypted, dtype=np.uint8) ^ _keystream(length, password))
    return _text_from_bytes(data)

# ---------- UI ----------
st.set_page_config(page_title="Image Steganography (LSB)", page_icon="🕵️", layout="centered")
st.title("🕵️ Image Steganography – Demo")
st.caption("Hide a short text message inside an image, and reveal it later. (Optional password scrambling).")

mode = st.sidebar.radio("Mode", ["Hide message", "Reveal message"])
st.sidebar.info("Tip: Prefer PNG for lossless saving. JPEG may alter bits when re-saved.")

if mode == "Hide message":
    img_file = st.file_uploader("Upload cover image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    msg = st.text_area("Secret message", height=120, placeholder="Type the text you want to hide…")
    pwd = st.text_input("Optional password (scrambles payload)", type="password")
    if img_file and msg:
        image = Image.open(img_file)
        st.image(image, caption="Cover image", use_container_width=True)
        if st.button("🔐 Hide message"):
            try:
                stego = hide_message(image, msg, pwd)
                buf = io.BytesIO()
                # Save as PNG to preserve LSBs
                stego.save(buf, format="PNG")
                st.success("Message hidden successfully!")
                st.image(stego, caption="Stego image (looks the same)", use_container_width=True)
                st.download_button("⬇️ Download stego image (PNG)", data=buf.getvalue(),
                                   file_name="stego.png", mime="image/png")
                # Show capacity info
                h, w = _ensure_rgb(image).size[1], _ensure_rgb(image).size[0]
                capacity = (h * w * 3) // 8
                st.caption(f"Approx capacity: ~{capacity} bytes. Your message: {len(msg.encode('utf-8'))} bytes.")
            except Exception as e:
                st.error(f"Error: {e}")

elif mode == "Reveal message":
    img_file = st.file_uploader("Upload stego image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    pwd = st.text_input("Password (if used during hide)", type="password")
    if img_file:
        image = Image.open(img_file)
        st.image(image, caption="Stego image", use_container_width=True)
        if st.button("🕵️ Reveal message"):
            try:
                text = reveal_message(image, pwd)
                st.success("Hidden message:")
                st.code(text)
            except Exception as e:
                st.error(f"Error: {e}")