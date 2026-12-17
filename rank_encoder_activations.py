import csv
import json
import pickle
import shutil
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import encoder_model_vit as model_vit
from encoder_dataloader import normalize_image_deterministic
from data_maker.options import Options


HCP_LOC_LABELS = (20, 21)


class NSDImageDataset(Dataset):
    def __init__(self, image_path, image_ids):
        self.image_path = image_path
        self.image_ids = image_ids
        self._images = None

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        if self._images is None:
            self._images = h5py.File(self.image_path, "r")
        image_id = self.image_ids[index]
        image = self._images[image_id][:]
        normalized = normalize_image_deterministic(image)
        return index, torch.from_numpy(normalized)


class PNGImageDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        with Image.open(self.image_paths[index]) as image:
            image_array = np.asarray(image.convert("RGB"))
        normalized = normalize_image_deterministic(image_array)
        return index, torch.from_numpy(normalized)


def load_nifti(path):
    return np.asarray(nib.load(str(path)).dataobj)


def build_roi_masks(roi_dir, functional_volume_mask, early_visual_mask):
    functional_mask = functional_volume_mask.astype(bool)
    early_in_output = early_visual_mask[functional_mask]
    hcp = load_nifti(roi_dir / "HCP_MMP1.nii.gz").astype(np.int32)

    floc_specs = {
        "faces": ("floc-faces.nii.gz", "floc_facestval.nii.gz", None),
        "places": ("floc-places.nii.gz", "floc_placestval.nii.gz", None),
        "bodies": ("floc-bodies.nii.gz", "floc_bodytval.nii.gz", None),
        "words": ("floc-words.nii.gz", "floc_characterstval.nii.gz", None),
        "FFA": ("floc-faces.nii.gz", "floc_facestval.nii.gz", (2, 3)),
        "OFA": ("floc-faces.nii.gz", "floc_facestval.nii.gz", (1,)),
        "PPA": ("floc-places.nii.gz", "floc_placestval.nii.gz", (2,)),
        "OPA": ("floc-places.nii.gz", "floc_placestval.nii.gz", (1,)),
        "RSC": ("floc-places.nii.gz", "floc_placestval.nii.gz", (3,)),
    }

    volume_masks = {}
    for name, (atlas_name, tstat_name, labels) in floc_specs.items():
        atlas = load_nifti(roi_dir / atlas_name).astype(np.int32)
        tstat = load_nifti(roi_dir.parent / tstat_name)
        label_mask = atlas > 0 if labels is None else np.isin(atlas, labels)
        volume_masks[name] = label_mask & (tstat > 2)

    volume_masks["LOC"] = np.isin(hcp, HCP_LOC_LABELS)

    output_masks = {}
    for name, volume_mask in volume_masks.items():
        if volume_mask.shape != functional_mask.shape:
            raise ValueError(f"{name} ROI shape does not match the functional mask")
        selected = volume_mask[functional_mask]
        output_mask = np.concatenate(
            (selected[early_in_output], selected[~early_in_output])
        )
        if output_mask.any():
            output_masks[name] = output_mask

    if not output_masks:
        raise ValueError("No requested ROI contains any predicted voxels")
    return output_masks


def load_image_ids(image_path, stimulus_csv):
    with h5py.File(image_path, "r") as image_file:
        image_ids = sorted(image_file.keys())
    with open(stimulus_csv, newline="", encoding="utf-8") as csv_file:
        stimulus_ids = {
            str(int(row["cocoId"])).zfill(12)
            for row in csv.DictReader(csv_file)
            if row["cocoId"]
        }
    if len(image_ids) != 73000:
        raise ValueError(f"Expected 73,000 cached images, found {len(image_ids)}")
    missing = stimulus_ids.difference(image_ids)
    extra = set(image_ids).difference(stimulus_ids)
    if missing or extra:
        raise ValueError(f"Image cache mismatch: {len(missing)} missing, {len(extra)} extra")
    return image_ids


def create_output(output_path, image_ids, voxel_count):
    output = h5py.File(output_path, "x")
    output.create_dataset(
        "coco_ids",
        data=np.asarray([int(image_id) for image_id in image_ids], dtype=np.int64),
    )
    output.create_dataset(
        "predicted_betas",
        shape=(len(image_ids), voxel_count),
        dtype=np.float32,
        chunks=(min(16, len(image_ids)), voxel_count),
        compression="lzf",
    )
    output.create_dataset("completed", shape=(len(image_ids),), dtype=np.bool_, fillvalue=False)
    return output


def load_encoder(args, subject, early_count, higher_count):
    projector = getattr(model_vit, args.projector)(
        num_early_output={str(subject): early_count},
        num_higher_output={str(subject): higher_count},
    )
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    projector.load_state_dict(checkpoint["network"], strict=True)
    del checkpoint
    projector.to("cuda:0").eval()

    feature_extractor = model_vit.feature_extractor_vit([3, 5]).to("cuda:0").eval()
    for parameter in feature_extractor.parameters():
        parameter.requires_grad_(False)
    return feature_extractor, projector, checkpoint_path


def infer_dataset(dataset, output, args, subject, total_voxels, feature_extractor, projector):
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    with torch.inference_mode():
        for indices, images in loader:
            row_indices = indices.numpy()
            pending = ~output["completed"][row_indices]
            if not pending.any():
                continue
            indices_to_run = row_indices[pending]
            images = images[pending].to("cuda:0", non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                features = feature_extractor(images)
            predicted = projector(
                features[0][0].float(),
                features[0][1].float(),
                features[1].float(),
                [subject],
            ).float()
            if predicted.shape != (len(indices_to_run), total_voxels):
                raise ValueError(f"Unexpected encoder output shape: {tuple(predicted.shape)}")
            output["predicted_betas"][indices_to_run] = predicted.cpu().numpy()
            output["completed"][indices_to_run] = True
            output.flush()
            done = int(output["completed"][:].sum())
            if done % max(args.batch_size * 100, 1) == 0 or done == len(dataset):
                print(f"Inferred {done:,}/{len(dataset):,} images", flush=True)


def create_diffusion_output(output_path, image_paths, source_rois, voxel_count):
    string_dtype = h5py.string_dtype(encoding="utf-8")
    stored_paths = [path.as_posix() for path in image_paths]
    output = h5py.File(output_path, "x")
    output.create_dataset("image_paths", data=stored_paths, dtype=string_dtype)
    output.create_dataset("generated_rois", data=source_rois, dtype=string_dtype)
    output.create_dataset(
        "predicted_betas",
        shape=(len(image_paths), voxel_count),
        dtype=np.float32,
        chunks=(min(16, len(image_paths)), voxel_count),
        compression="lzf",
    )
    output.create_dataset("completed", shape=(len(image_paths),), dtype=np.bool_, fillvalue=False)
    return output


def predict_all(args):
    subject = args.subjects[0]
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this 73,000-image inference run")

    output_dir = Path(args.output_dir) / args.activations_folder
    output_dir.mkdir(parents=True, exist_ok=False)
    image_ids = load_image_ids(args.image_path, args.stimulus_csv)
    if args.max_images is not None:
        if args.max_images < 1:
            raise ValueError("--max-images must be positive")
        image_ids = image_ids[:args.max_images]

    with open(args.functional_mask, "rb") as mask_file:
        functional_masks = pickle.load(mask_file)
    volume_functional_mask = functional_masks[subject - 1].astype(bool)
    early_visual = load_nifti(args.early_visual_map) > 0.5
    early_in_functional_mask = early_visual[volume_functional_mask]
    early_count = int(early_in_functional_mask.sum())
    total_voxels = int(volume_functional_mask.sum())
    higher_count = total_voxels - early_count

    feature_extractor, projector, checkpoint_path = load_encoder(
        args, subject, early_count, higher_count
    )

    output_path = output_dir / "predicted_activations.h5"
    output = create_output(output_path, image_ids, total_voxels)
    dataset = NSDImageDataset(args.image_path, image_ids)
    infer_dataset(
        dataset,
        output,
        args,
        subject,
        total_voxels,
        feature_extractor,
        projector,
    )

    if not output["completed"][:].all():
        missing_count = int(len(image_ids) - output["completed"][:].sum())
        output.close()
        raise RuntimeError(f"Inference incomplete: {missing_count} images remain")

    roi_masks = build_roi_masks(
        Path(args.roi_dir),
        volume_functional_mask,
        early_visual,
    )
    ranked_dir = output_dir / "top_images"
    ranked_dir.mkdir(exist_ok=True)
    with h5py.File(args.image_path, "r") as images_file:
        for roi_name, roi_mask in roi_masks.items():
            roi_indices = np.flatnonzero(roi_mask)
            scores = np.empty(len(image_ids), dtype=np.float32)
            for start in range(0, len(image_ids), 256):
                end = min(start + 256, len(image_ids))
                betas = output["predicted_betas"][start:end, roi_indices]
                scores[start:end] = betas.mean(axis=1)
            top_indices = np.argsort(scores)[-10:][::-1]

            roi_dir = ranked_dir / roi_name
            roi_dir.mkdir(exist_ok=True)
            with open(roi_dir / "top10.csv", "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(["rank", "coco_id", "mean_predicted_beta", "voxel_count"])
                for rank, index in enumerate(top_indices, start=1):
                    image_id = image_ids[int(index)]
                    score = float(scores[index])
                    writer.writerow([rank, int(image_id), score, len(roi_indices)])
                    Image.fromarray(images_file[image_id][:]).save(
                        roi_dir / f"{rank:02d}_{image_id}_{score:.5f}.jpg",
                        quality=95,
                    )
            print(f"{roi_name}: ranked {len(roi_indices):,} voxels; saved top 10")

    output.attrs["subject"] = subject
    output.attrs["projector"] = args.projector
    output.attrs["checkpoint"] = str(checkpoint_path.resolve())
    output.attrs["image_count"] = len(image_ids)
    output.attrs["early_voxels"] = early_count
    output.attrs["higher_voxels"] = higher_count
    output.close()
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as metadata_file:
        json.dump(
            {
                "subject": subject,
                "projector": args.projector,
                "checkpoint": str(checkpoint_path.resolve()),
                "image_count": len(image_ids),
                "early_voxels": early_count,
                "higher_voxels": higher_count,
                "rois": {name: int(mask.sum()) for name, mask in roi_masks.items()},
            },
            metadata_file,
            indent=2,
        )


def evaluate_diffusion(args):
    subject = args.subjects[0]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to evaluate diffusion images")

    model_dir = Path(args.output_dir) / args.projector
    diffusion_dir = model_dir / "diffusion" / f"S{subject}"
    image_paths = []
    generated_rois = []
    source_counts = {}
    for roi_name in args.diffusion_rois:
        roi_dir = diffusion_dir / f"{roi_name}_all_t2"
        roi_images = sorted(roi_dir.glob("*.png"))
        if not roi_images:
            raise FileNotFoundError(f"No diffusion PNGs found for {roi_name}: {roi_dir}")
        source_counts[roi_name] = len(roi_images)
        image_paths.extend(roi_images)
        generated_rois.extend([roi_name] * len(roi_images))

    evaluation_dir = model_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=False)

    with open(args.functional_mask, "rb") as mask_file:
        functional_masks = pickle.load(mask_file)
    volume_functional_mask = functional_masks[subject - 1].astype(bool)
    early_visual = load_nifti(args.early_visual_map) > 0.5
    early_in_functional_mask = early_visual[volume_functional_mask]
    early_count = int(early_in_functional_mask.sum())
    total_voxels = int(volume_functional_mask.sum())
    higher_count = total_voxels - early_count

    all_roi_masks = build_roi_masks(
        Path(args.roi_dir),
        volume_functional_mask,
        early_visual,
    )
    missing_rois = set(args.diffusion_rois).difference(all_roi_masks)
    if missing_rois:
        raise ValueError(f"No predicted voxels for ROI(s): {', '.join(sorted(missing_rois))}")
    roi_masks = {name: all_roi_masks[name] for name in args.diffusion_rois}

    feature_extractor, projector, checkpoint_path = load_encoder(
        args, subject, early_count, higher_count
    )
    relative_paths = [path.relative_to(model_dir) for path in image_paths]
    output_path = evaluation_dir / "predicted_activations.h5"
    output = create_diffusion_output(
        output_path,
        relative_paths,
        generated_rois,
        total_voxels,
    )
    infer_dataset(
        PNGImageDataset(image_paths),
        output,
        args,
        subject,
        total_voxels,
        feature_extractor,
        projector,
    )
    if not output["completed"][:].all():
        missing_count = int(len(image_paths) - output["completed"][:].sum())
        output.close()
        raise RuntimeError(f"Diffusion evaluation incomplete: {missing_count} images remain")

    beta_matrix = output["predicted_betas"][:]
    scores = np.empty((len(image_paths), len(roi_masks)), dtype=np.float32)
    roi_voxel_counts = {}
    for roi_index, (roi_name, roi_mask) in enumerate(roi_masks.items()):
        roi_indices = np.flatnonzero(roi_mask)
        roi_voxel_counts[roi_name] = len(roi_indices)
        scores[:, roi_index] = beta_matrix[:, roi_indices].mean(axis=1)

    string_dtype = h5py.string_dtype(encoding="utf-8")
    for dataset_name in ("roi_names", "roi_scores"):
        if dataset_name in output:
            del output[dataset_name]
    output.create_dataset("roi_names", data=list(roi_masks), dtype=string_dtype)
    output.create_dataset("roi_scores", data=scores, dtype=np.float32)
    output.flush()

    with open(evaluation_dir / "roi_scores.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "generated_roi"] + [f"mean_{roi}" for roi in roi_masks])
        for index, image_path in enumerate(relative_paths):
            writer.writerow(
                [image_path.as_posix(), generated_rois[index]]
                + [float(value) for value in scores[index]]
            )

    rankings_dir = evaluation_dir / "rankings"
    top_images_dir = evaluation_dir / "top_images"
    rankings_dir.mkdir(exist_ok=True)
    top_images_dir.mkdir(exist_ok=True)
    for roi_index, (roi_name, roi_mask) in enumerate(roi_masks.items()):
        roi_indices = np.flatnonzero(roi_mask)
        ordered_indices = np.argsort(scores[:, roi_index])[::-1]
        with open(rankings_dir / f"{roi_name}.csv", "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["rank", "mean_predicted_beta", "generated_roi", "image_path", "voxel_count"])
            for rank, index in enumerate(ordered_indices, start=1):
                writer.writerow(
                    [
                        rank,
                        float(scores[index, roi_index]),
                        generated_rois[index],
                        relative_paths[index].as_posix(),
                        len(roi_indices),
                    ]
                )

        roi_top_dir = top_images_dir / roi_name
        roi_top_dir.mkdir(exist_ok=True)
        for rank, index in enumerate(ordered_indices[:10], start=1):
            destination = roi_top_dir / (
                f"{rank:02d}_{generated_rois[index]}_{image_paths[index].name}"
            )
            if not destination.exists():
                shutil.copy2(image_paths[index], destination)
        print(f"{roi_name}: ranked {len(image_paths)} images; saved top 10")

    output.attrs["subject"] = subject
    output.attrs["projector"] = args.projector
    output.attrs["checkpoint"] = str(checkpoint_path.resolve())
    output.attrs["image_count"] = len(image_paths)
    output.attrs["early_voxels"] = early_count
    output.attrs["higher_voxels"] = higher_count
    output.close()
    with open(evaluation_dir / "run_metadata.json", "w", encoding="utf-8") as metadata_file:
        json.dump(
            {
                "subject": subject,
                "projector": args.projector,
                "checkpoint": str(checkpoint_path.resolve()),
                "image_count": len(image_paths),
                "source_image_counts": source_counts,
                "evaluation_rois": roi_voxel_counts,
            },
            metadata_file,
            indent=2,
        )


def parse_args():
    options = Options()
    options.parser.add_argument("--activations-folder", default="brain_encoder_rankings_s1_default")
    options.parser.add_argument("--inference-batch-size", type=int, default=16)
    options.parser.add_argument("--workers", type=int, default=4)
    options.parser.add_argument("--max-images", type=int)
    options.parser.add_argument("--diffusion-evaluation", action="store_true")
    options.parser.add_argument(
        "--diffusion-rois",
        nargs="+",
        choices=["RSC", "PPA", "OPA", "FFA", "OFA"],
        default=["RSC", "PPA", "OPA", "FFA", "OFA"],
    )
    args = options.parse()
    if args.subjects != [1]:
        raise ValueError("The available ROI and functional masks are for subject 1 only")

    args.checkpoint_dir = Path(args.checkpoint_path)
    checkpoints = sorted(
        args.checkpoint_dir.glob("*.chkpt"),
        key=lambda path: int(path.stem),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {args.checkpoint_dir}")
    args.checkpoint = checkpoints[-1]
    args.stimulus_csv = Path(args.experiment_dir) / "nsd_stim_info_merged.csv"
    args.early_visual_map = args.early_visual_path.format(str(args.subjects[0]))
    args.roi_dir = Path(args.roi_root.format(str(args.subjects[0])))
    args.functional_mask = args.volume_functional_path
    args.batch_size = args.inference_batch_size
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.diffusion_evaluation:
        evaluate_diffusion(arguments)
    else:
        predict_all(arguments)
