"""Isolated NVIDIA Difix3D+ (`nvidia/difix_ref`) enhancer and diffusers 0.29..0.43+ compatibility bridge."""

from __future__ import annotations

import gc
import importlib
import sys
import types
from typing import Any, Sequence

from ..registry import DIFIX_REF_HF_REVISION, resolve_difix_ref_revision
from .base import RefineEnhancer

_DIFIX_PIPELINE_CLASS_CACHE: dict[tuple[Any, Any], type[Any]] = {}


def _import_difix_runtime_components() -> dict[str, Any]:
    """Import and verify every runtime component required by `nvidia/difix_ref` (`DifixPipeline`)."""
    import diffusers
    import peft
    import torch
    import transformers

    diffusion_pipeline_cls = getattr(diffusers, "DiffusionPipeline", None)
    if not (
        isinstance(diffusion_pipeline_cls, type)
        and callable(getattr(diffusion_pipeline_cls, "from_pretrained", None))
    ):
        raise ImportError("diffusers.DiffusionPipeline with from_pretrained is required for DifixPipeline")

    ddpm_scheduler_cls = getattr(diffusers, "DDPMScheduler", None)
    if ddpm_scheduler_cls is None:
        try:
            sched_mod = importlib.import_module("diffusers.schedulers")
            ddpm_scheduler_cls = getattr(sched_mod, "DDPMScheduler", None)
        except ImportError:
            ddpm_scheduler_cls = None
    if not isinstance(ddpm_scheduler_cls, type):
        raise ImportError("diffusers.DDPMScheduler is required for nvidia/difix_ref")

    vae_image_processor_cls = getattr(diffusers, "VaeImageProcessor", None)
    if vae_image_processor_cls is None:
        try:
            ip_mod = importlib.import_module("diffusers.image_processor")
            vae_image_processor_cls = getattr(ip_mod, "VaeImageProcessor", None)
        except ImportError:
            vae_image_processor_cls = None
    if not isinstance(vae_image_processor_cls, type):
        raise ImportError("diffusers.image_processor.VaeImageProcessor is required for DifixPipeline")

    clip_text_model = getattr(transformers, "CLIPTextModel", None)
    clip_tokenizer = getattr(transformers, "CLIPTokenizer", None)
    if not (isinstance(clip_text_model, type) and isinstance(clip_tokenizer, type)):
        raise ImportError("transformers.CLIPTextModel and CLIPTokenizer are required for DifixPipeline")

    if not hasattr(peft, "LoraConfig"):
        raise ImportError("peft.LoraConfig is required by nvidia/difix_ref custom VAE")

    import einops

    if not hasattr(einops, "rearrange"):
        raise ImportError("einops.rearrange is required by nvidia/difix_ref custom UNet")

    # Bridge diffusers 0.29..0.43+ layout/mixin renames for nvidia/difix_ref custom UNet & VAE (authored on 0.25.1).
    try:
        importlib.import_module("diffusers.models.unet_2d_blocks")
    except ImportError as exc:
        try:
            sys.modules["diffusers.models.unet_2d_blocks"] = importlib.import_module(
                "diffusers.models.unets.unet_2d_blocks"
            )
        except ImportError:
            raise ImportError(
                "diffusers.models.unet_2d_blocks (or diffusers.models.unets.unet_2d_blocks) is required by nvidia/difix_ref custom UNet"
            ) from exc

    try:
        importlib.import_module("diffusers.models.unet_2d_condition")
    except ImportError:
        try:
            sys.modules["diffusers.models.unet_2d_condition"] = importlib.import_module(
                "diffusers.models.unets.unet_2d_condition"
            )
        except ImportError:
            pass

    try:
        loaders_mod = importlib.import_module("diffusers.loaders")
        if not hasattr(loaders_mod, "FromOriginalVAEMixin"):
            mixin_bases = tuple(
                c
                for c in (
                    getattr(loaders_mod, "FromOriginalModelMixin", None),
                    getattr(loaders_mod, "PeftAdapterMixin", None),
                )
                if isinstance(c, type)
            ) or (object,)
            setattr(loaders_mod, "FromOriginalVAEMixin", type("FromOriginalVAEMixin", mixin_bases, {}))
    except ImportError:
        pass

    try:
        emb_mod = importlib.import_module("diffusers.models.embeddings")
        if not hasattr(emb_mod, "PositionNet"):
            fallback_pos = getattr(emb_mod, "GLIGENTextBoundingboxProjection", None) or type("PositionNet", (), {})
            setattr(emb_mod, "PositionNet", fallback_pos)
    except ImportError:
        pass

    pipeline_output_cls: Any = None
    try:
        out_mod = importlib.import_module("diffusers.pipelines.stable_diffusion.pipeline_output")
        pipeline_output_cls = getattr(out_mod, "StableDiffusionPipelineOutput", None)
    except ImportError:
        pipeline_output_cls = None

    return {
        "torch": torch,
        "DiffusionPipeline": diffusion_pipeline_cls,
        "DDPMScheduler": ddpm_scheduler_cls,
        "VaeImageProcessor": vae_image_processor_cls,
        "CLIPTextModel": clip_text_model,
        "CLIPTokenizer": clip_tokenizer,
        "StableDiffusionPipelineOutput": pipeline_output_cls,
    }


def _build_builtin_difix_pipeline_class() -> type[Any]:
    """Construct a real, self-contained `DifixPipeline` subclass of `diffusers.DiffusionPipeline`."""
    comps = _import_difix_runtime_components()
    base_cls = comps["DiffusionPipeline"]
    vae_img_proc_cls = comps["VaeImageProcessor"]
    pipeline_output_cls = comps["StableDiffusionPipelineOutput"]

    cache_key = (base_cls, vae_img_proc_cls)
    cached = _DIFIX_PIPELINE_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    class DifixPipeline(base_cls):  # type: ignore[misc,valid-type]
        """Self-contained NVIDIA Difix3D+ (`nvidia/difix_ref`) single-step reference-conditioned pipeline."""

        model_cpu_offload_seq = "text_encoder->unet->vae"
        _optional_components = ["safety_checker", "feature_extractor", "image_encoder"]
        _exclude_from_cpu_offload = ["safety_checker"]

        def __init__(
            self,
            vae: Any,
            text_encoder: Any,
            tokenizer: Any,
            unet: Any,
            scheduler: Any,
            safety_checker: Any = None,
            feature_extractor: Any = None,
            image_encoder: Any = None,
            requires_safety_checker: bool = False,
        ) -> None:
            super().__init__()
            if hasattr(self, "register_modules"):
                self.register_modules(
                    vae=vae,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    unet=unet,
                    scheduler=scheduler,
                    safety_checker=safety_checker,
                    feature_extractor=feature_extractor,
                    image_encoder=image_encoder,
                )
            else:
                self.vae = vae
                self.text_encoder = text_encoder
                self.tokenizer = tokenizer
                self.unet = unet
                self.scheduler = scheduler
                self.safety_checker = safety_checker
                self.feature_extractor = feature_extractor
                self.image_encoder = image_encoder

            block_out = getattr(getattr(self.vae, "config", None), "block_out_channels", (128, 256, 512, 512))
            self.vae_scale_factor = 2 ** (len(block_out) - 1)
            self.image_processor = vae_img_proc_cls(vae_scale_factor=self.vae_scale_factor)
            if hasattr(self, "register_to_config"):
                self.register_to_config(requires_safety_checker=requires_safety_checker)

        def enable_vae_slicing(self) -> None:
            if hasattr(self.vae, "enable_slicing"):
                self.vae.enable_slicing()

        def enable_vae_tiling(self) -> None:
            if hasattr(self.vae, "enable_tiling"):
                self.vae.enable_tiling()

        def __call__(
            self,
            prompt: str | Sequence[str] = "remove degradation",
            image: Any = None,
            ref_image: Any = None,
            num_inference_steps: int = 1,
            timesteps: Sequence[int] | None = None,
            guidance_scale: float = 0.0,
            generator: Any = None,
            output_type: str = "pil",
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            import torch

            if image is None:
                raise ValueError("DifixPipeline requires `image` input")
            prompts = [prompt] if isinstance(prompt, str) else list(prompt)

            device = getattr(self, "_execution_device", None)
            if device is None:
                device = getattr(self.unet, "device", None)
            if device is None and hasattr(self.unet, "parameters"):
                try:
                    device = next(self.unet.parameters()).device
                except StopIteration:
                    device = "cpu"
            if device is None:
                device = "cpu"

            unet_dtype = getattr(self.unet, "dtype", None)
            if unet_dtype is None:
                unet_dtype = getattr(torch, "float32", None)
            vae_dtype = getattr(self.vae, "dtype", unet_dtype)

            with torch.inference_mode():
                max_len = int(getattr(self.tokenizer, "model_max_length", 77))
                text_inputs = self.tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=max_len,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = text_inputs.input_ids
                if hasattr(input_ids, "to"):
                    input_ids = input_ids.to(device)
                prompt_embeds = self.text_encoder(input_ids)[0]
                if hasattr(prompt_embeds, "to"):
                    prompt_embeds = prompt_embeds.to(device=device, dtype=unet_dtype)

                img_t = self.image_processor.preprocess(image)
                if hasattr(img_t, "to"):
                    img_t = img_t.to(device=device, dtype=vae_dtype)
                target_batch = int(img_t.shape[0])

                if ref_image is not None:
                    ref_t = self.image_processor.preprocess(ref_image)
                    if hasattr(ref_t, "to"):
                        ref_t = ref_t.to(device=device, dtype=vae_dtype)
                    enc_in = torch.cat([img_t, ref_t], dim=0)
                else:
                    enc_in = img_t

                enc_out = self.vae.encode(enc_in)
                if hasattr(enc_out, "latent_dist"):
                    latents = enc_out.latent_dist.sample(generator)
                elif hasattr(enc_out, "latents"):
                    latents = enc_out.latents
                else:
                    latents = enc_out

                scaling_factor = float(getattr(getattr(self.vae, "config", None), "scaling_factor", 0.18215))
                latents = latents * scaling_factor
                if hasattr(latents, "to"):
                    latents = latents.to(device=device, dtype=unet_dtype)

                if ref_image is not None:
                    prompt_embeds = torch.cat([prompt_embeds, prompt_embeds], dim=0)

                if timesteps is not None:
                    ts_list = [int(t) for t in timesteps]
                    try:
                        self.scheduler.set_timesteps(timesteps=ts_list, device=device)
                    except TypeError:
                        self.scheduler.set_timesteps(len(ts_list), device=device)
                        self.scheduler.timesteps = torch.tensor(ts_list, device=device)
                else:
                    self.scheduler.set_timesteps(int(num_inference_steps), device=device)

                for t in self.scheduler.timesteps:
                    latent_model_input = self.scheduler.scale_model_input(latents, t)
                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                    )[0]
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if ref_image is not None:
                    latents = latents[:target_batch]

                vae_enc = getattr(self.vae, "encoder", None)
                vae_dec = getattr(self.vae, "decoder", None)
                if vae_enc is not None and vae_dec is not None and hasattr(vae_enc, "current_down_blocks"):
                    down_blocks = vae_enc.current_down_blocks
                    if ref_image is not None and isinstance(down_blocks, (list, tuple)):
                        vae_dec.incoming_skip_acts = [b[:target_batch] for b in down_blocks]
                    else:
                        vae_dec.incoming_skip_acts = down_blocks

                if output_type == "latent":
                    decoded = latents
                else:
                    decode_in = latents / scaling_factor
                    if hasattr(decode_in, "to"):
                        decode_in = decode_in.to(dtype=vae_dtype)
                    decoded = self.vae.decode(decode_in, return_dict=False)[0]
                    if ref_image is not None and getattr(decoded, "shape", [target_batch])[0] > target_batch:
                        decoded = decoded[:target_batch]
                    if hasattr(decoded, "to") and hasattr(torch, "float32"):
                        decoded = decoded.to(dtype=torch.float32)
                    do_denorm = [True] * int(getattr(decoded, "shape", [target_batch])[0])
                    decoded = self.image_processor.postprocess(
                        decoded, output_type=output_type, do_denormalize=do_denorm
                    )

            if hasattr(self, "maybe_free_model_hooks"):
                self.maybe_free_model_hooks()
            if not return_dict:
                return (decoded, None)
            if pipeline_output_cls is not None:
                return pipeline_output_cls(images=decoded, nsfw_content_detected=None)
            return types.SimpleNamespace(images=decoded, nsfw_content_detected=None)

    DifixPipeline.__name__ = "DifixPipeline"
    DifixPipeline.__qualname__ = "DifixPipeline"
    _DIFIX_PIPELINE_CLASS_CACHE[cache_key] = DifixPipeline
    return DifixPipeline


def get_difix_pipeline_class() -> type[Any]:
    """Return the concrete `DifixPipeline` class for `nvidia/difix_ref`."""
    for mod_name in ("pipeline_difix", "difix.pipeline_difix"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, "DifixPipeline", None)
        if isinstance(cls, type) and callable(getattr(cls, "from_pretrained", None)):
            return cls
    return _build_builtin_difix_pipeline_class()


class DifixRefEnhancer(RefineEnhancer):
    """Opt-in NVIDIA Difix3D+ (`nvidia/difix_ref`, non-commercial) bf16 enhancer."""

    model_id = "difix_ref"
    license = "non-commercial"
    repo_id = "nvidia/difix_ref"
    hf_revision = DIFIX_REF_HF_REVISION

    def __init__(self, repo_id: str | None = None, hf_revision: str | None = None) -> None:
        self.repo_id = repo_id or self.repo_id
        self.hf_revision = resolve_difix_ref_revision(hf_revision)
        self._pipe: Any = None
        self._device: str = "cuda"

    def load(
        self,
        device: str = "cuda",
        dtype: str = "bfloat16",
        *,
        low_vram: bool = False,
    ) -> None:
        import torch

        pipeline_cls = get_difix_pipeline_class()
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self._device = device
        self._pipe = pipeline_cls.from_pretrained(
            self.repo_id,
            revision=self.hf_revision,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )
        self._pipe.to(device)
        if low_vram:
            for attr in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
                fn = getattr(self._pipe, attr, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
        if hasattr(self._pipe, "set_progress_bar_config"):
            self._pipe.set_progress_bar_config(disable=True)

    def enhance_view(
        self,
        rendered_image: Any,
        reference_image: Any | None = None,
        alpha_map: Any | None = None,
        *,
        mode: str = "repair_artifacts",
        strength: str = "balanced",
        prompt: str | None = None,
    ) -> Any:
        if self._pipe is None:
            raise RuntimeError("DifixRefEnhancer.load() must be called before enhance_view()")
        import torch

        default_prompts = {
            "repair_artifacts": "remove degradation and floating artifacts, preserve scene details",
            "water_reflective": "remove water surface floaters and reconstruct coherent reflections",
            "fill_angles": "remove degradation and complete missing regions consistently with reference view",
            "sky_outpaint": "clean sky horizon and remove floating sky artifacts",
        }
        text_prompt = prompt or default_prompts.get(mode, default_prompts["repair_artifacts"])
        timestep_map = {"conservative": 150, "balanced": 199, "aggressive": 249}
        timestep = timestep_map.get(strength, 199)

        call_kwargs: dict[str, Any] = {
            "prompt": text_prompt,
            "image": rendered_image,
            "num_inference_steps": 1,
            "timesteps": [timestep],
            "guidance_scale": 0.0,
        }
        if reference_image is not None:
            call_kwargs["ref_image"] = reference_image

        with torch.inference_mode():
            out = self._pipe(**call_kwargs)
        images = getattr(out, "images", out)
        return images[0] if isinstance(images, (list, tuple)) else images

    def unload(self) -> None:
        pipe = self._pipe
        self._pipe = None
        if pipe is not None:
            try:
                pipe.to("cpu")
            except Exception:
                pass
            del pipe
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
