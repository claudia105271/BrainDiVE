import torch
import os
import numpy as np
import random
from time import time

from encoder_dataloader import neural_loader
import encoder_model_vit as model_vit
from data_maker.options import Options


def worker_init_fn(worker_id):
    np.random.seed(worker_id)


def shuffle_shift(input_image, extent=4):
    offset_x = random.randint(-extent, extent)
    offset_y = random.randint(-extent, extent)
    orig_shape = input_image.shape
    temp = input_image[:,:, max(0,offset_x):min(orig_shape[2], orig_shape[2]+offset_x), max(0,offset_y):min(orig_shape[3], orig_shape[3]+offset_y)]
    temp = torch.nn.functional.pad(temp, (max(0, -offset_y),max(0,offset_y), max(0, -offset_x), max(0,offset_x)), mode='replicate')
    return temp

def train_net(other_args):
    device = torch.device("cuda:0")
    print("Using device:", device)
    print("GPU:", torch.cuda.get_device_name(device))

    torch.backends.cudnn.benchmark = True
    dataset = neural_loader(other_args)

    neural_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=other_args.batch_size, shuffle=True, num_workers=4,
        worker_init_fn=worker_init_fn, persistent_workers=True, drop_last=False
    )

    print(dataset.early_sizes, dataset.higher_sizes, "SIZES")
    print("Dataloader requires {} batches".format(len(neural_dataloader)))

    # Feature extractor
    extractor_choices = [3, 5, 9] if other_args.projector == "downproject_split" else [3, 5]
    feature_extractor = model_vit.feature_extractor_vit(extractor_choices)
    feature_extractor.to(device)
    feature_extractor.eval()

    # Projector
    projector_class = getattr(model_vit, other_args.projector)
    projector = projector_class(num_early_output=dataset.early_sizes, num_higher_output=dataset.higher_sizes)
    projector = projector.to(device)
    projector.train()

    print(projector.training, "TRAINING STATUS")

    # Resume checkpoint
    start_epoch = 1
    loaded_weights = False
    load_opt = False
    weights = None

    if other_args.resume:

        if not os.path.isdir(other_args.exp_dir):
            print("Missing save dir, exiting")
            return 1

        current_files = sorted(f for f in os.listdir(other_args.exp_dir) if f.endswith(".chkpt"))

        if len(current_files) > 0:

            latest = current_files[-1]
            start_epoch = int(latest.split(".")[0]) + 1

            print("Identified checkpoint {} with new starting epoch {}".format(latest, start_epoch))

            if start_epoch >= (other_args.epochs + 1):
                print("Training already completed.")
                return 1

            weight_loc = os.path.join(other_args.exp_dir, latest)
            weights = torch.load(weight_loc, map_location="cpu", weights_only=False)
            print("Checkpoint loaded {}".format(weight_loc))

            projector.load_state_dict(weights["network"])
            loaded_weights = True
            if "opt" in weights:
                load_opt = True

        if loaded_weights is False:
            raise RuntimeError("Resume indicated, but no checkpoint weights found!")

    criterion = torch.nn.MSELoss()
    decay = []
    no_decay = []

    for name, m in projector.named_parameters():

        if "higher" in name:
            decay.append(m)
            print(name, "ADDED decay")
        else:
            no_decay.append(m)

    higher_decay = 2e-2 if other_args.use_decay else 0.0
    other_decay = 1.5e-2 if other_args.use_decay else 0.0
    optimizer = torch.optim.AdamW([
        {'params': decay, 'lr': other_args.lr_init, 'weight_decay': higher_decay},
        {'params': no_decay, 'lr': other_args.lr_init, 'weight_decay': other_decay}],
        lr=other_args.lr_init, weight_decay=other_decay)

    print("USING AdamW with decay {} (higher={}, other={})".format(
        "enabled" if other_args.use_decay else "disabled", higher_decay, other_decay))

    if load_opt:
        print("Loading optimizer")
        optimizer.load_state_dict(weights["opt"])

    old_time = time() 
    for epoch in range(start_epoch, other_args.epochs+1):
        decay_rate = other_args.lr_decay
        new_lrate = other_args.lr_init * (decay_rate ** (epoch / other_args.epochs))
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lrate

        total_losses = 0
        cur_iter = 0

        for data_stuff in neural_dataloader:

            neural_data = data_stuff["neural_data"].to(device, non_blocking=True) # Flat tensor already
            image_data = data_stuff["image_data"][:,0].to(device, non_blocking=True) # collapse along batch
            subj_order = data_stuff["subject_id"].reshape(-1).tolist() # collapse along batch
            optimizer.zero_grad(set_to_none=True) 
            with torch.autocast("cuda"):
                with torch.no_grad():
                    features = feature_extractor(shuffle_shift(image_data)+torch.randn_like(image_data)*0.05)     

            # Projector prediction
            if other_args.projector == "downproject_split":
                predicted = projector(
                    features[0][0].float(),
                    features[0][1].float(),
                    features[0][2].float(),
                    features[1].float(),
                    subj_order,
                )
            else:
                predicted = projector(features[0][0].float(), features[0][1].float(), features[1].float(), subj_order)
            loss = criterion(predicted, neural_data)
            loss.backward()
            optimizer.step()

            total_losses += loss.detach().item()
            cur_iter += 1

        # Epoch statistics
        avg_loss = total_losses / max(cur_iter, 1)
        print("{}: Ending epoch {}, loss {}, time {}, lr {}".format(other_args.exp_name, epoch, avg_loss, time() - old_time, new_lrate))
        old_time = time()

        # Save checkpoint
        if (epoch % 20 == 0 or epoch == 1 or epoch > (other_args.epochs - 3)):

            save_name = str(epoch).zfill(5) + ".chkpt"
            save_dict = {
                "network": projector.state_dict(),
                "opt": optimizer.state_dict()
            }
            torch.save(save_dict, os.path.join(other_args.exp_dir, save_name))
            print("Saved checkpoint:", save_name)

    print("Wrapping up training {}".format(other_args.exp_name))
    return 1


if __name__ == '__main__':

    cur_args = Options().parse()
    cur_args.exp_name = "subject_{}_neurips_split_VIT_last_fully_linear"
    if cur_args.run_label:
        cur_args.exp_name = cur_args.exp_name + "__" + cur_args.run_label
    exp_name = cur_args.exp_name
    if len(cur_args.subject_id[0]) > 1:

        cur_args.subject_id = sorted([
            str(int(sbjid))
            for sbjid in cur_args.subject_id[0].split(",")
        ])

    exp_name_filled = exp_name.format("-".join(cur_args.subject_id))
    cur_args.exp_name = exp_name_filled

    if not os.path.isdir(cur_args.output_dir):
        print("Save directory {} does not exist, creating...".format(cur_args.output_dir))
        os.mkdir(cur_args.output_dir)

    exp_dir = os.path.join(cur_args.output_dir, exp_name_filled)
    cur_args.exp_dir = exp_dir
    print("Experiment directory is {}".format(exp_dir))

    if not os.path.isdir(exp_dir):
        os.mkdir(exp_dir)

    train_net(cur_args)

