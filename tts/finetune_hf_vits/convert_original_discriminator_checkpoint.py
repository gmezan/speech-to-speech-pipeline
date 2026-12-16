"""Convert VITS discriminator checkpoint and add it to an already converted VITS checkpoint."""

import argparse
import torch

from transformers.models.vits.modeling_vits import VitsModel
from transformers.models.vits.tokenization_vits import VitsTokenizer

from huggingface_hub import hf_hub_download

from utils.feature_extraction_vits import VitsFeatureExtractor
from utils.configuration_vits import VitsConfig, logging
from utils.modeling_vits_training import VitsDiscriminator, VitsModelForPreTraining

logging.set_verbosity_info()
logger = logging.get_logger("transformers.models.vits")


MAPPING = {
    "conv_post": "final_conv",
}
TOP_LEVEL_KEYS = []
IGNORE_KEYS = []


def load_discriminator_weights(discriminator, checkpoint_path):
    for disc in discriminator.discriminators:
        disc.apply_weight_norm()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = {}
    for key, value in checkpoint["model"].items():
        for original, converted in MAPPING.items():
            key = key.replace(original, converted)
        state_dict[key] = value
    expected = set(discriminator.state_dict())
    extra_keys = {key for key in set(state_dict) - expected if not key.endswith(".attn.bias")}
    missing_keys = {key for key in expected - set(state_dict) if not key.endswith(".attn.bias")}
    if extra_keys or missing_keys:
        raise ValueError(f"Discriminator keys do not match: extra={extra_keys}, missing={missing_keys}")
    discriminator.load_state_dict(state_dict, strict=False)
    for disc in discriminator.discriminators:
        disc.remove_weight_norm()


@torch.no_grad()
def convert_checkpoint(
    language_code,
    pytorch_dump_folder_path,
    checkpoint_path=None,
    generator_checkpoint_path=None,
    repo_id=None,
):
    """
    Copy/paste/tweak model's weights to transformers design.
    """
    if language_code is not None:
        checkpoint_path = hf_hub_download(repo_id="facebook/mms-tts", subfolder=f"full_models/{language_code}", filename="D_100000.pth")
        generator_checkpoint_path = f"facebook/mms-tts-{language_code}"
    
    config = VitsConfig.from_pretrained(generator_checkpoint_path)
    generator = VitsModel.from_pretrained(generator_checkpoint_path)

    discriminator = VitsDiscriminator(config)

    if checkpoint_path is not None:
        load_discriminator_weights(discriminator, checkpoint_path)

    model = VitsModelForPreTraining(config)

    # load weights
    model.text_encoder = generator.text_encoder
    model.flow = generator.flow
    model.decoder = generator.decoder
    model.duration_predictor = generator.duration_predictor
    model.posterior_encoder = generator.posterior_encoder

    if config.num_speakers > 1:
        model.embed_speaker = generator.embed_speaker

    model.discriminator = discriminator
    tokenizer = VitsTokenizer.from_pretrained(generator_checkpoint_path, verbose=False)
    feature_extractor = VitsFeatureExtractor(sampling_rate=model.config.sampling_rate, feature_size=80)

    model.save_pretrained(pytorch_dump_folder_path)
    tokenizer.save_pretrained(pytorch_dump_folder_path)
    feature_extractor.save_pretrained(pytorch_dump_folder_path)

    if repo_id:
        print("Pushing to the hub...")
        model.push_to_hub(repo_id)
        tokenizer.push_to_hub(repo_id)
        feature_extractor.push_to_hub(repo_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--language_code", default=None, type=str, help="""If set, indicates the language code of the MMS checkpoint to convert. 
                        In that case, it will automatically creates the right MMS checkpoint in the HF required format.
                        If used, `checkpoint_path` and `generator_checkpoint_path` are ignored.""")
    
    parser.add_argument(
        "--checkpoint_path", default=None, type=str, help="Local path to original discriminator checkpoint. Ignored if `language_code` is used."
    )
    parser.add_argument(
        "--generator_checkpoint_path", default=None, type=str, help="Path to the 🤗 generator (VitsModel). Ignored if `language_code` is used."
    )
    parser.add_argument(
        "--pytorch_dump_folder_path", required=True, default=None, type=str, help="Path to the output PyTorch model."
    )
    parser.add_argument(
        "--push_to_hub", default=None, type=str, help="Where to upload the converted model on the 🤗 hub."
    )
    
    parser.add_argument("--initialize_discriminator", action="store_true",
                        help="Initialize the discriminator with seed 42 for a supplied generator.")
    args = parser.parse_args()
    if args.initialize_discriminator:
        if args.language_code or not args.generator_checkpoint_path or args.checkpoint_path:
            parser.error("--initialize_discriminator requires --generator_checkpoint_path and no discriminator checkpoint")
        torch.manual_seed(42)
    elif not args.language_code and not (args.generator_checkpoint_path and args.checkpoint_path):
        parser.error("Provide --language_code or the generator and discriminator checkpoints")
    convert_checkpoint(
        args.language_code,
        args.pytorch_dump_folder_path,
        args.checkpoint_path,
        args.generator_checkpoint_path,
        args.push_to_hub,
    )
