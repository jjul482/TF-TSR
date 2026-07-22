import tensorflow as tf
import numpy as np
from OWMLayer_3Layers_ErrorCorrection import OWMLayer as MNIST_OWMLayer
from use_OWMLayer_2Layers import OWMLayer
import os
import random
import sys
import time
import datetime
from pyinstrument import Profiler
from tensorflow.python.client import device_lib

class OWM:
    def __init__(self):
        self.name = "OWM"
        random.seed(4)
        np.random.seed(4)
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # ignore warning

    def change_gpu(self, gpu):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    def init_parameters(self, dataset, batch_size=40, epochs=20, val_test_size=1, max_replay_per_batch = 20, alpha=0.0009):
        # Parameters
        # ==================================================
        tf.flags.DEFINE_integer("num_checkpoints", 3, "Number of checkpoints to store (default: 5)")
        tf.flags.DEFINE_boolean("allow_soft_placement", True, "Allow device soft device placement")
        tf.flags.DEFINE_boolean("log_device_placement", False, "Log placement of ops on devices")
        tf.app.flags.DEFINE_string("buckets", "", "")
        tf.app.flags.DEFINE_string("checkpointDir", "", "oss info")
        tf.flags.DEFINE_integer("num_class", dataset.num_classes, "")
        tf.flags.DEFINE_integer("batch_size", batch_size, "Batch Size (default: 64)")
        tf.flags.DEFINE_integer("epoch", epochs, "")
        self.FLAGS = tf.flags.FLAGS
        # ==================================================
        test_type = self.name + "_" + dataset.name + "_RESULTS.txt"
        sys.stdout = open(os.getcwd() + "/" + test_type, "w+")
        # ==================================================

    def train(self, dataset):
        #Get ALL imagenet test set data in one_hot format for use with feed_dict
        n_values = np.max(dataset.y_test) + 1
        all_labels = np.eye(n_values)[dataset.y_test]
        all_labels = np.reshape(all_labels, (len(all_labels), dataset.num_classes))

        # Training
        # ==================================================
        g1 = tf.Graph()
        middle = 800
        with g1.as_default():
            if "MNIST" in dataset.name:
                OWM = MNIST_OWMLayer([[dataset.features + 1, middle], [middle + 1, middle], [middle + 1, dataset.num_classes]], seed_num=79)
            else:
                OWM = OWMLayer([[dataset.features + 1, middle], [middle + 1, dataset.num_classes]], seed_num=79, features=dataset.features, classes=dataset.num_classes)

        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        with tf.Session(graph=g1, config=config) as sess1:
            # Initialize all variables
            init = [tf.global_variables_initializer(), tf.local_variables_initializer()]
            sess1.run(init)
            task_num = dataset.num_tasks
            for j in range(0, task_num):
                start = time.time()
                print("Training Disjoint " + dataset.name + " %d" % (j + 1))
                #CC: Print timestamp
                print(datetime.datetime.now())
                # Update the parameters
                epoch_owm = self.FLAGS.epoch
                batch_size_owm = self.FLAGS.batch_size
                all_data = len(dataset.data_list[j].train.labels[:])
                all_step = all_data*epoch_owm//batch_size_owm
                for current_step in range(all_step):
                    lamda = current_step/all_step
                    batch_xs, batch_ys = dataset.data_list[j].train.next_batch(batch_size_owm)
                    # 3 or 2 layer
                    if "MNIST" in dataset.name:
                        alpha_arr = np.array([[0.9 * 0.001 ** lamda, 1.0 * 0.1 ** lamda, 0.6]])
                        lr_arr = np.array([[0.2]])
                    else:
                        lr_arr = np.array([[0.1]])
                        alpha_arr = np.array([[1.0 * 0.005 ** lamda, 1.0]])
                    feed_dict = {
                        OWM.input_x: batch_xs,
                        OWM.input_y: batch_ys,
                        OWM.lr_array: lr_arr,
                        OWM.alpha_array: alpha_arr,
                    }
                    acc, loss,  _, = sess1.run([OWM.accuracy, OWM.loss, OWM.back_forward], feed_dict,)
                end = time.time()
                print("Training time for task {}: {}".format(j + 1, end - start))
                print("Test on Previous Datasets:")
                for i_test in range(j + 1):
                    feed_dict = {
                        OWM.input_x: dataset.data_list[i_test].test.images[:],
                        OWM.input_y: dataset.data_list[i_test].test.labels[:],
                    }
                    accu, loss = sess1.run([OWM.accuracy, OWM.loss], feed_dict)
                    print("Test:->>>[{:d}/{:d}], acc: {:.2f} %".format(i_test + 1, task_num, accu * 100))
                #DBP validation accuracy
                print("Validation on Previous Datasets:")
                for i_val in range(j + 1):
                    feed_dict = {
                        OWM.input_x: dataset.data_list[i_val].validation.images[:],
                        OWM.input_y: dataset.data_list[i_val].validation.labels[:],
                    }
                    #DBP include correct and incorrect validation examples indices
                    accu, loss, predicted_validation_examples = sess1.run([OWM.accuracy, OWM.loss, OWM.predicted_validation_examples], feed_dict)
                    print("Validation:->>>[{:d}/{:d}], acc: {:.2f} %".format(i_val + 1, task_num, accu * 100))
            feed_dict = {
                OWM.input_x: dataset.x_test[:],
                OWM.input_y: all_labels[:],
            }
            accu, loss = sess1.run([OWM.accuracy, OWM.loss], feed_dict)
            print("Average Final Test Accuracy over all Tasks {:g} %\n".format(accu * 100))
            print(datetime.datetime.now(), "END")