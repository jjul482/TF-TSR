from Preprocessing import Preprocessing
import tensorflow as tf
import sys
import argparse
import os
from OWM import OWM
from CEC import CEC
from TFTSR import TFTSR

def main(_):
    parser = argparse.ArgumentParser(description="Set model, dataset and training parameters.")

    parser.add_argument("--model", help="Select OWM, CEC or TSR for training.", required=True)
    parser.add_argument("--dataset", help="Select MNIST, FASHION_MNIST, CIFAR100 or COIL100 for training.", required=True)
    parser.add_argument("--tasks", help="Number of tasks. Must be divisible by class number.", type=int, default=10)
    parser.add_argument("--gpu", help="Select GPU for CUDA. -1 for no GPU.", type=int, default=0)
    parser.add_argument("--val_test_size", help="TSR parameter. Number of validation samples tested between each batch.", type=int, default=1)
    parser.add_argument("--max_replay_per_batch", help="TSR parameter. Maximum number of replayed samples that can be added to a batch.", type=int, default=20)
    parser.add_argument("--alpha", help="TSR parameter. Drift detector parameter.", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--training_samples", type=int, default=5)
    parser.add_argument("--order_samples", type=int, default=20)
    parser.add_argument("--train_split", type=float, default=0.20)
    parser.add_argument("--val_split", type=float, default=0.10)
    parser.add_argument("--vmax", type=float, default=50)
    parser.add_argument("--delta", type=float, default=0.8)
    parser.add_argument("--tmbmax", type=float, default=50)
    parser.add_argument("--disperse_task_prop", type=float, default=0.0)
    parser.add_argument("--task_blend_prop", type=float, default=0.0)
    args = parser.parse_args()

    model = None
    if args.model.upper() == "OWM":
        model = OWM()
    elif args.model.upper() == "CEC":
        model = CEC()
    elif args.model.upper() == "TFTSR":
        model = TFTSR()
    else:
        raise ValueError("Invalid model, must be OWM, CEC, TSR")

    if args.dataset.upper() not in ["MNIST", "FASHION_MNIST", "CIFAR100", "COIL100", "MINI_IMAGENET"]:
        raise ValueError("Invalid dataset, must be MNIST, FASHION_MNIST, CIFAR100, COIL100, MINI_IMAGENET")
    else:
        dataset_name = args.dataset.upper()

    vmax = args.vmax
    delta = args.delta
    tmbmax = args.tmbmax
    tasks = args.tasks
    gpu = args.gpu
    batch_size = args.batch_size
    epochs = args.epochs
    NUM_TRAINING_SAMPLES = args.training_samples
    NUM_ORDER_SAMPLES = args.order_samples
    train_split = args.train_split
    val_split = args.val_split
    val_test_size = args.val_test_size
    max_replay_per_batch = args.max_replay_per_batch
    alpha = args.alpha
    disperse_task_prop = args.disperse_task_prop
    task_blend_prop = args.task_blend_prop

    dataset = Preprocessing(num_tasks=tasks, train_sample=train_split, val_split=val_split, dataset_name=dataset_name,
                            dispersed_tasks=disperse_task_prop, task_blend=task_blend_prop)
    dataset.init_dataset()

    model.init_parameters(dataset, batch_size=batch_size, epochs=epochs, val_test_size=val_test_size,
                          max_replay_per_batch=max_replay_per_batch, alpha=alpha, delta=delta, vmax=vmax, tmbmax=tmbmax)
    model.change_gpu(gpu)

    for n in range(1, NUM_TRAINING_SAMPLES+1):
        dataset.init_dataset()
        # Randomised task orders for each training/validation split
        for s in range(1, NUM_ORDER_SAMPLES+1):
            print("Training sample:", n, "Order sample:", s)
            dataset.shuffle_tasks()
            model.train(dataset)

if __name__ == '__main__':
    tf.app.run()