import io
import random
import torch
import streamlit as st
from diffusers import StableDiffusionPipeline, EulerAncestralDiscreteScheduler

device = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu")


@st.cache_resource(show_spinner=False)
def load_pipeline(model_id: str, enable_safety_checker: bool, enable_vae_optimizations: bool, enable_xformers: bool):
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipe.scheduler.config)

    if not enable_safety_checker:
        try:
            pipe.safety_checker = None
        except Exception:
            pass

    pipe = pipe.to(device)

    if enable_vae_optimizations:
        try:
            pipe.enable_vae_slicing()
            pipe.enable_vae_tiling()
        except Exception:
            pass

    if device == "cuda":
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
        if enable_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
    return pipe


st.set_page_config(page_title="Image Generation",
                   page_icon="🎨", layout="wide")
st.title("🎨 Image Generation")
st.caption(f"Device: {device}")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    model_id = st.text_input(
        "Model ID", value="runwayml/stable-diffusion-v1-5")
    prompt = st.text_area(
        "Prompt", value="A beautiful sunset over a calm ocean", height=100)
    negative_prompt = st.text_area(
        "Negative Prompt",
        value="low quality, text, error, deformed, ugly, blurry",
        height=80,
    )

    st.markdown("**Presets**")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        quality_preset = st.selectbox(
            "Quality", ["Fast", "Balanced", "Quality"], index=1)
    with col_p2:
        aspect_preset = st.selectbox(
            "Aspect", ["1:1", "3:2", "2:3", "16:9", "9:16"], index=0)

    def aspect_to_size(name: str):
        base = 512
        mapping = {
            "1:1": (base, base),
            "3:2": (768, 512),
            "2:3": (512, 768),
            "16:9": (768, 432),
            "9:16": (432, 768),
        }
        return mapping.get(name, (512, 512))

    preset_width, preset_height = aspect_to_size(aspect_preset)

    if quality_preset == "Fast":
        default_steps, default_guidance = 15, 5.5
    elif quality_preset == "Quality":
        default_steps, default_guidance = 35, 8.5
    else:
        default_steps, default_guidance = 25, 7.5

    num_inference_steps = st.slider(
        "Steps", min_value=10, max_value=75, value=default_steps, step=1)
    guidance_scale = st.slider("Guidance Scale", min_value=1.0,
                               max_value=20.0, value=float(default_guidance), step=0.5)

    col_w, col_h = st.columns(2)
    with col_w:
        width = st.select_slider(
            "Width", options=[384, 448, 512, 576, 640, 704, 768], value=int(preset_width))
    with col_h:
        height = st.select_slider(
            "Height", options=[384, 448, 512, 576, 640, 704, 768], value=int(preset_height))

    seed_mode = st.radio("Seed", options=["Fixed", "Random"], horizontal=True)
    seed = st.number_input("Fixed Seed", value=42, step=1,
                           disabled=(seed_mode == "Random"))

    with st.expander("Performance options"):
        enable_safety_checker = st.checkbox(
            "Enable safety checker (slower)", value=False)
        enable_vae_optimizations = st.checkbox(
            "Enable VAE slicing/tiling (recommended)", value=True)
        enable_xformers = st.checkbox(
            "Enable xFormers attention (CUDA)", value=True, disabled=(device != "cuda"))
        use_cpu_offload = st.checkbox(
            "Enable CPU offload (low VRAM)", value=False)

    generate_btn = st.button("Generate Image", type="primary")

pipe = load_pipeline(model_id, enable_safety_checker,
                     enable_vae_optimizations, enable_xformers)
if device == "cuda" and use_cpu_offload:
    try:
        pipe.enable_model_cpu_offload()
    except Exception:
        pass

tabs = st.tabs(["Generate", "History", "About"])

with tabs[0]:
    if generate_btn:
        actual_seed = random.randint(
            0, 2**32 - 1) if seed_mode == "Random" else int(seed)
        generator = torch.Generator(device=device).manual_seed(actual_seed)

        with st.spinner("Generating... this can take a few seconds."):
            if device == "cuda":
                torch.backends.cudnn.benchmark = True
            with torch.inference_mode():
                image = pipe(
                    prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=int(num_inference_steps),
                    guidance_scale=float(guidance_scale),
                    width=int(width),
                    height=int(height),
                    generator=generator,
                ).images[0]

        st.session_state.history.insert(0, {
            "image": image,
            "seed": actual_seed,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": int(num_inference_steps),
            "guidance": float(guidance_scale),
            "size": (int(width), int(height)),
            "model": model_id,
        })

        col1, col2 = st.columns([3, 2])
        with col1:
            st.image(
                image, caption=f"Seed: {actual_seed}", width='stretch')

        with col2:
            st.subheader("Download")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            buffer.seek(0)
            st.download_button(
                label="Download PNG",
                data=buffer,
                file_name="generated_image.png",
                mime="image/png",
            )

#            st.subheader("Details")
#            st.write(
#                {
#                    "steps": num_inference_steps,
#                    "guidance_scale": guidance_scale,
#                    "width": width,
#                    "height": height,
#                    "seed": actual_seed,
#                    "model_id": model_id,
#                }
#            )
    else:
        st.info("Set your prompt and click Generate Image.")

with tabs[1]:
    st.subheader("History")
    if len(st.session_state.history) == 0:
        st.write("No images yet.")
    else:
        if st.button("Clear History"):
            st.session_state.history = []

        cols = st.columns(3)
        for idx, entry in enumerate(st.session_state.history):
            col = cols[idx % 3]
            with col:
                st.image(
                    entry["image"], caption=f"Seed {entry['seed']} - {entry['size'][0]}x{entry['size'][1]}")

                if st.button(f"Delete Image", key=f"delete_{idx}"):
                    st.session_state.history.pop(idx)
                    st.experimental_rerun()

                with st.expander("Details"):
                    st.write({
                        "prompt": entry["prompt"],
                        "negative_prompt": entry["negative_prompt"],
                        "steps": entry["steps"],
                        "guidance": entry["guidance"],
                        "size": entry["size"],
                        "model": entry["model"],
                    })

with tabs[2]:
    st.markdown("""
    - This app uses Stable Diffusion v1-5 via Diffusers.
    - For faster results on CUDA: enable xFormers and use the Fast preset.
    - Larger resolutions and higher steps increase generation time.
    """)
