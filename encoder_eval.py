import os
import torch.distributed as dist
import torch
import h5py
import numpy as np
from time import time

from encoder_dataloader import neural_loader
import encoder_model_vit as model_vit
from data_maker.options import Options
torch.backends.cudnn.benchmark=True

def test_net(rank, other_args):
    output_device = rank
    torch.cuda.set_device(rank)
    torch.backends.cudnn.benchmark = True
    dataset = neural_loader(other_args)
    extractor_choices = [3, 5, 9] if other_args.projector == "downproject_split" else [3, 5]
    feature_extractor = model_vit.feature_extractor_vit(extractor_choices)
    feature_extractor.to(rank)
    feature_extractor.eval()
    projector_class = getattr(model_vit, other_args.projector)
    projector = projector_class(num_early_output=dataset.early_sizes, num_higher_output=dataset.higher_sizes)

    if rank == 0:
        print("Dataloader requires {} batches".format(len(dataset.testing_set)))


    loaded_weights = False
    if 1:
        if not os.path.isdir(other_args.checkpoint_path):
            print("Missing save dir, exiting")
            return 1
        else:
            current_files = sorted(os.listdir(other_args.checkpoint_path))
            if len(current_files)>0:
                latest = current_files[-1]
                start_epoch = int(latest.split(".")[0]) + 1
                if rank == 0:
                    print("Identified checkpoint {} with new starting epoch {}".format(latest, start_epoch))

                map_location = 'cpu'
                weight_loc = os.path.join(other_args.checkpoint_path, latest)
                weights = torch.load(weight_loc, map_location=map_location)
                if rank == 0:
                    print("Checkpoint loaded {}".format(weight_loc))
                projector.load_state_dict(weights["network"])
                loaded_weights = True
                if "opt" in weights:
                    load_opt = 1
        if loaded_weights is False:
            print("Resume indicated, but no weights found!")
            exit()

    _ = projector.to(rank)
    ddp_projector = projector
    ddp_projector.eval()
    print("TRAINING STATUS", ddp_projector.training)
    if rank == 0:
        old_time = time()
    # file_
    criterion = torch.nn.MSELoss()
    losses = 0.0
    offset = 0.0
    output_dir = os.path.join(other_args.output_dir, "eval")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "{}.h5py".format(other_args.exp_name))
    print("Saving to {}".format(output_path))
    file = h5py.File(output_path, "w")

    with torch.no_grad():
        print("Total {} for testing".format(len(dataset.testing_set)))
        for data_stuff_idx in range(len(dataset.testing_set)):
            if data_stuff_idx%50 == 0 and data_stuff_idx>0:
                print(data_stuff_idx, losses/offset)
            data_stuff = dataset.get_item_test(data_stuff_idx)
            neural_data = data_stuff["neural_data"][None].reshape(-1).to(output_device, non_blocking=True) # Flat tensor already
            image_data = data_stuff["image_data"][None].reshape(-1,3,224,224).to(output_device, non_blocking=True) # collapse along batch
            subj_order = data_stuff["subject_id"][None].reshape(-1).tolist() # collapse along batch
            features = feature_extractor(image_data)
            if other_args.projector == "downproject_split":
                predicted = ddp_projector(
                    features[0][0],
                    features[0][1],
                    features[0][2],
                    features[1],
                    subj_order,
                ).reshape(-1)
            else:
                predicted = ddp_projector(features[0][0], features[0][1], features[1], subj_order).reshape(-1)
            losses += criterion(predicted, neural_data)
            offset += 1.0
            file.create_dataset("{}_gt".format(dataset.eval_key),data=neural_data.cpu().numpy().astype(np.single))
            file.create_dataset("{}_eval".format(dataset.eval_key), data=predicted.cpu().numpy().astype(np.single))
    file.close()
    return 1


if __name__ == '__main__':
    cur_args = Options().parse()
    cur_args.subject_id = sorted(
        [str(int(subject)) for subject in cur_args.subject_id]
    )
    exp_name = "subject_{}_neurips_split_VIT_last_fully_linear"
    if cur_args.run_label:
        exp_name = exp_name + "__" + cur_args.run_label
    cur_args.exp_name = exp_name.format("-".join(cur_args.subject_id))

    cur_args.checkpoint_path = os.path.join(cur_args.output_dir, cur_args.exp_name)
    print("Loading checkpoint from {}".format(cur_args.checkpoint_path)) 
    world_size = cur_args.gpus
    test_net(0,cur_args)
