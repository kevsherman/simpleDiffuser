from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline, AutoencoderKL, UniPCMultistepScheduler
from diffusers.utils import load_image
from PIL import Image
import torch
import numpy as np
import cv2

pipe = None

def init():
    global pipe
    try:
        print("Initializing depth ControlNet...")

        controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-canny-sdxl-1.0",
            torch_dtype=torch.bfloat16,
            use_safetensors=True
        ).to("cuda")

        print("Initializing autoencoder...")

        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.bfloat16).to("cuda")

        print("Initializing SDXL pipeline...")

        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            controlnet=controlnet,
            vae=vae,
            torch_dtype=torch.bfloat16,
            use_safetensors=True
        ).to("cuda")

        pipe.enable_model_cpu_offload()

        # speed up diffusion process with faster scheduler and memory optimization
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    except Exception as e:
        print(f"Failed to initialize the pipeline: {e}")
        raise e

def run_pipeline(image, positive_prompt, negative_prompt, options):
    try: 
        print("Running pipeline with positive prompt")

        print("Here are the options")
        print(options)

        prompt = positive_prompt or "aerial view, a futuristic research complex in a bright foggy jungle, hard lighting"
        negative_prompt = negative_prompt or 'low quality, bad quality, sketches'

        image = image or load_image("https://huggingface.co/datasets/hf-internal-testing/diffusers-images/resolve/main/sd_controlnet/hf-logo.png")

        controlnet_conditioning_scale = 0.5  # recommended for good generalization

        image = np.array(image)
        image = cv2.Canny(image, 100, 200)
        image = image[:, :, None]
        image = np.concatenate([image, image, image], axis=2)
        image = Image.fromarray(image)

        print("Image processed with Canny edge detection and prepared for pipeline.")

        images = pipe(
            prompt, negative_prompt=negative_prompt, image=image, controlnet_conditioning_scale=controlnet_conditioning_scale,
            ).images
        
        print("Pipeline run completed. Generated images")

        # images[0].save(f"hug_lab.png")

        return images
    
    except Exception as e:
        print(f"Failed to run pipline: {e}")
        raise e