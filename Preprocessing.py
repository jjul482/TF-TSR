from tensorflow.keras.datasets import mnist
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.datasets import cifar100
from sklearn.model_selection import train_test_split
from tensorflow.contrib.learn.python.learn.datasets import base
from tensorflow.contrib.learn.python.learn.datasets.mnist import DataSet
from tensorflow.python.framework import dtypes
import numpy as np
import random
import os
import imageio
from PIL import Image
from tensorflow.keras.utils import to_categorical
import itertools as IT

class Preprocessing:
    def __init__(self, num_tasks, train_sample, val_split, dataset_name, dispersed_tasks=0.0, task_blend=0.0):
        random.seed(4)
        np.random.seed(4)
        self.num_tasks = num_tasks
        self.train_sample = train_sample
        self.val_split = val_split
        self.random_state = 1
        self.name = dataset_name
        self.dispersed_tasks = dispersed_tasks
        self.task_blend = task_blend

    def init_dataset(self):
        if self.name == "MNIST":
            self.init_MNIST()
        if self.name == "FASHION_MNIST":
            self.init_FashionMNIST()
        if self.name == "CIFAR100":
            self.init_CIFAR100()
        if self.name == "COIL100":
            self.init_COIL100()
        if self.name == "MINI_IMAGENET":
            self.init_mini_imagenet()

    def init_mini_imagenet(self):
        self.features = 64*64*3
        self.num_classes = 100

        imagenet_dir = os.getcwd() + '/mini-imagenet'
        subdirs = [x[0] for x in os.walk(imagenet_dir)]
        subdirs.pop(0)
        data_x = []
        data_y = []
        known_classes = {}

        for subdir in subdirs:
            for filename in os.listdir(subdir):
                if subdir not in known_classes:
                    known_classes[subdir] = len(known_classes)
                file = os.path.join(subdir, filename)
                img = Image.open(file)
                if img.mode != "RGB":
                    continue
                data_x.append(np.asarray(img))
                data_y.append([known_classes[subdir]])

        data_x = np.asarray(data_x)
        data_y = np.asarray(data_y)
        data_x = np.reshape(data_x, (len(data_x), self.features))
        data_x = data_x.astype('float32')

        x_train, x_test, y_train, y_test = train_test_split(data_x, data_y, test_size=0.15)

        self.y_test = y_test
        self.x_test = x_test
        r = random.choices(list(range(len(x_train))), k=int(len(x_train)))
        x_train = x_train[r]
        y_train = y_train[r]
        y_train = y_train.flatten()

        self.random_state += 1

        self.image_sets_list = [x_train, x_test]
        self.labels_sets_list = [y_train, y_test]
        return self.shuffle_tasks()


    def init_COIL100(self):
        self.features = 128 * 128 * 3
        self.num_classes = 100
        data_x = []
        data_y = []
        dataset_dir = os.getcwd() + '/coil-100'

        # Read images and extract labels
        for filename in os.listdir(dataset_dir):
            if filename.endswith(".png"):
                image = Image.open(os.path.join(dataset_dir, filename))
                image = image.resize((64, 64))
                label = int(filename.split("_")[0][3:])-1  # Extract object number from filename
                data_x.append(np.asarray(image))
                data_y.append(label)

        data_x = np.asarray(data_x)
        data_y = np.asarray(data_y)
        data_x = np.reshape(data_x, (len(data_x), self.features))
        data_x = data_x.astype('float32')

        x_train, x_test, y_train, y_test = train_test_split(data_x, data_y, test_size=0.15)

        self.y_test = y_test
        self.x_test = x_test
        r = random.choices(list(range(len(x_train))), k=int(len(x_train)))
        x_train = x_train[r]
        y_train = y_train[r]
        y_train = y_train.flatten()

        self.random_state += 1

        self.image_sets_list = [x_train, x_test]
        self.labels_sets_list = [y_train, y_test]
        return self.shuffle_tasks()

    def init_CIFAR100(self):
        self.features = 32*32*3
        self.num_classes = 100

        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
        full_train_size = len(x_train)

        self.y_test = y_test
        x_train = np.reshape(x_train, (len(x_train), self.features))
        x_test = np.reshape(x_test, (len(x_test), self.features))
        x_train = x_train.astype('float32')
        x_test = x_test.astype('float32')
        self.x_test = x_test
        r = random.choices(list(range(len(x_train))), k=int(len(x_train)))
        x_train = x_train[r]
        y_train = y_train[r]
        y_train = y_train.flatten()

        self.random_state += 1

        self.image_sets_list = [x_train, x_test]
        self.labels_sets_list = [y_train, y_test]
        return self.shuffle_tasks()

    def init_FashionMNIST(self):
        self.features = 28 * 28
        self.num_classes = 10

        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        full_train_size = len(x_train)

        self.y_test = y_test
        x_train = np.reshape(x_train, (len(x_train), self.features))
        x_test = np.reshape(x_test, (len(x_test), self.features))
        x_train = x_train.astype('float32')
        x_test = x_test.astype('float32')
        self.x_test = x_test
        r = random.choices(list(range(len(x_train))), k=int(len(x_train)))
        x_train = x_train[r]
        y_train = y_train[r]

        self.random_state += 1

        self.image_sets_list = [x_train, x_test]
        self.labels_sets_list = [y_train, y_test]
        return self.shuffle_tasks()

    def init_MNIST(self):
        self.features = 28*28
        self.num_classes = 10

        (x_train, y_train), (x_test, y_test) = mnist.load_data()

        self.y_test = y_test
        x_train = np.reshape(x_train, (len(x_train), self.features))
        x_test = np.reshape(x_test, (len(x_test), self.features))
        x_train = x_train.astype('float32')
        x_test = x_test.astype('float32')
        self.x_test = x_test
        r = random.choices(list(range(len(x_train))), k=int(len(x_train)))
        x_train = x_train[r]
        y_train = y_train[r]

        self.random_state += 1

        self.image_sets_list = [x_train, x_test]
        self.labels_sets_list = [y_train, y_test]
        return self.shuffle_tasks()

    def split_data_old(self, cond):
        sets_list = []
        for i in range(2):
            class_indices = []
            for j in range(len(cond)):
                class_indices += np.where(self.labels_sets_list[i] == cond[j])
            class_indices = tuple([np.array(class_indices[0])])
            temp = self.image_sets_list[i][class_indices,]
            x = temp[0, :, :]
            temp2 = self.labels_sets_list[i][class_indices,]
            ytemp = temp2[0, :]
            y = np.eye(self.num_classes)[ytemp]
            y = np.reshape(y, (len(y), self.num_classes))
            sets_list.append(DataSet(x, y, dtype=dtypes.float32, reshape=False))

        data_list = base.Datasets(train=sets_list[0], validation=[], test=sets_list[1])
        return data_list

    def split_data(self, cond):
        sets_list = []
        for i in range(2):
            class_indices = []
            for j in range(len(cond)):
                class_indices += np.where(self.labels_sets_list[i] == cond[j])
            class_indices = tuple([np.array(class_indices[0])])
            temp = self.image_sets_list[i][class_indices,]
            x = temp[0, :, :]
            temp2 = self.labels_sets_list[i][class_indices,]
            y = temp2[0, :]
            sets_list.append([x,y])

        if len(self.images[0]) == 0:
            self.images[0] = sets_list[0][0]
            self.images[1] = sets_list[1][0]
            self.labels[0] = sets_list[0][1]
            self.labels[1] = sets_list[1][1]
        else:
            self.images[0] = np.concatenate((self.images[0], sets_list[0][0]))
            self.images[1] = np.concatenate((self.images[1], sets_list[1][0]))
            self.labels[0] = np.concatenate((self.labels[0], sets_list[0][1]))
            self.labels[1] = np.concatenate((self.labels[1], sets_list[1][1]))

    def shuffle_tasks_random(self):
        train = DataSet(self.image_sets_list[0], self.labels_sets_list[0], dtype=dtypes.float32, reshape=False)
        test = DataSet(self.image_sets_list[1], self.labels_sets_list[1], dtype=dtypes.float32, reshape=False)
        self.data = base.Datasets(train=train, test=test, validation=[])
        return self.data

    def isolate_tasks(self):
        self.tasks_images = []
        self.tasks_labels = []
        classes_per_task = int(self.num_classes / self.num_tasks)
        classes = [t for t in range(self.num_classes)]
        random.shuffle(classes)
        for task in range(0, self.num_classes, classes_per_task):
            class_indices = []
            for c in classes[task:(task + classes_per_task)]:
                class_indices += list(np.where(self.labels_sets_list[0] == c)[0])
            class_indices = np.array(class_indices)
            x = np.array(self.image_sets_list[0])[class_indices]
            y = np.array(self.labels_sets_list[0])[class_indices]
            p = np.random.permutation(len(x))
            x = x[p]
            y = y[p]
            self.tasks_images.append(x)
            self.tasks_labels.append(y)

    def evenly_spaced(self, items):
        return [item[1] for item in
                sorted(IT.chain.from_iterable(
                    zip(IT.count(start=1.0 / (len(seq) + 1),
                                 step=1.0 / (len(seq) + 1)), seq)
                    for seq in items))]

    def disperse_tasks(self):
        num_dispersed_tasks = int(round(self.dispersed_tasks * self.num_tasks))
        chosen_tasks = random.sample(range(self.num_tasks), num_dispersed_tasks)
        chosen_tasks_examples = []
        for t in sorted(chosen_tasks, reverse=True):
            images = self.tasks_images.pop(t)
            labels = self.tasks_labels.pop(t)
            for i in range(len(images)):
                chosen_tasks_examples.append([images[i], labels[i]])
        random.shuffle(chosen_tasks_examples)
        remaining_data = [[self.tasks_images[i][j], self.tasks_labels[i][j]] for i in range(len(self.tasks_images)) for j in range(len(self.tasks_images[i]))]
        if len(chosen_tasks_examples) > 0:
            dispersed = self.evenly_spaced([remaining_data, chosen_tasks_examples])
        else:
            dispersed = remaining_data
        return dispersed

    def blend_tasks(self):
        blended_labels = self.tasks_labels[0]
        for i in range(1, len(self.tasks_labels)):
            num_items = len(self.tasks_labels[i]) * self.tasks_labels
            task_current = blended_labels[-num_items:]
            blended_labels = blended_labels[:len(blended_labels) - num_items]
            task_next = self.tasks_labels[i][num_items:]

            new_task = [c for items in zip(task_current, task_next) for c in items]
            blended_labels.extend(new_task)
        print(blended_labels)


    def shuffle_tasks(self):
        self.isolate_tasks()
        if self.task_blend > 0:
            blended = self.blend_tasks()
        else:
            dispersed = self.disperse_tasks()
            self.images = [[i[0] for i in dispersed],self.image_sets_list[1]]
            self.labels = [[i[1] for i in dispersed],self.labels_sets_list[1]]
        train = DataSet(np.array(self.images[0]), np.array(self.labels[0]), dtype=dtypes.float32, reshape=False)
        test = DataSet(np.array(self.images[1]), np.array(self.labels[1]), dtype=dtypes.float32, reshape=False)
        self.data = base.Datasets(train=train, test=test, validation=[])
        return self.data

    def shuffle_tasks_old(self):
        self.images = [[], []]
        self.labels = [[], []]
        classes_per_task = int(self.num_classes / self.num_tasks)
        task_order = [t for t in range(self.num_classes)]
        random.shuffle(task_order)
        self.split_data(task_order[0:classes_per_task])
        for i in range(classes_per_task, self.num_classes, classes_per_task):
            self.split_data(task_order[i:(i + classes_per_task)])
        train = DataSet(np.array(self.images[0]), np.array(self.labels[0]), dtype=dtypes.float32, reshape=False)
        test = DataSet(np.array(self.images[1]), np.array(self.labels[1]), dtype=dtypes.float32, reshape=False)
        self.data = base.Datasets(train=train, test=test, validation=[])
        return self.data


if __name__ == "__main__":
    main()