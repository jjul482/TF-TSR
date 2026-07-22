import tensorflow as tf
import numpy as np
from OWMLayer_3Layers_ErrorCorrection import OWMLayer as MNIST_OWMLayer
from use_OWMLayer_2Layers import OWMLayer
import os
import random
import sys
import time
import datetime
from replay_buffer import ReplayBuffer
from val_buffer import ValBuffer
from tasks import Tasks
from pyinstrument import Profiler
from tensorflow.python.client import device_lib
import math
from KSWIN import KSWIN
from skmultiflow.drift_detection import DDM
from CircularQueue import CircularQueue
from TMB import TMB
from tensorflow.keras.utils import to_categorical

class TFTSR:
    def __init__(self):
        self.name = "TFTSR"
        self.RVI_removal = 20
        random.seed(4)
        np.random.seed(4)
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # ignore warning

    def change_gpu(self, gpu):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    def init_parameters(self, dataset, batch_size=40, epochs=20, val_test_size=1, max_replay_per_batch = 20, alpha=0.0009, delta=0.8, vmax=50, tmbmax=50):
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
        self.val_test_size = val_test_size
        self.no_ec_per_batch = max_replay_per_batch
        self.alpha = alpha
        self.vmax=vmax
        self.tmbmax=tmbmax
        self.delta=delta
        # ==================================================
        test_type = "{}_{}_{}_{}_{}_{}_{}_RESULTS.txt".format(self.name, dataset.name, delta, tmbmax, vmax, max_replay_per_batch, dataset.dispersed_tasks)
        os.mkdir(os.getcwd() + "/{} Results p{} q{}/".format(self.name, dataset.dispersed_tasks, dataset.task_blend))
        sys.stdout = open(os.getcwd() + "/{} Results p{} q{}/".format(self.name, dataset.dispersed_tasks, dataset.task_blend) + test_type, "w+")
        # ==================================================

    def running_mean(self, x, m):
        cumsum = np.cumsum(np.insert(x, 0, 0))
        return (cumsum[m:] - cumsum[:-m]) / float(m)

    def train(self, dataset):
        m = 2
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

        # CEC dict for storing incorrect val examples from previous tasks
        dict_incorrect_valid = {}
        with tf.Session(graph=g1, config=config) as sess1:
            # Initialize all variables
            init = [tf.global_variables_initializer(), tf.local_variables_initializer()]
            sess1.run(init)
            tasks = Tasks()
            validation_buffer = ValBuffer(tasks=tasks, max_task_size=self.vmax, alpha=self.alpha, num_classes=dataset.num_classes)
            replay_buffer = ReplayBuffer(tasks=tasks, max_task_size=50, num_classes=dataset.num_classes)
            tmb = TMB(max_size=self.tmbmax, num_classes=dataset.num_classes, delta=self.delta)
            queue = CircularQueue()

            start = time.time()
            testing_time = 0
            #CC: Print timestamp
            print(datetime.datetime.now())
            # Update the parameters
            epoch_owm = self.FLAGS.epoch
            batch_size_owm = self.FLAGS.batch_size
            all_data = len(dataset.data.train.labels[:])
            print("No task training instances", all_data)

            no_training_per_batch = batch_size_owm
            all_step = all_data * epoch_owm // batch_size_owm

            # CEC: number of batches for current training task
            if all_data % batch_size_owm == 0:
                no_batches = all_data // batch_size_owm
            else:
                no_batches = all_data // batch_size_owm + 1

            # CEC: Checks if variation examples have all been added
            finished = False

            task_incorrect_xs = {}
            task_incorrect_ys = {}

            #profiler = Profiler()
            #profiler.start()
            testing_interval = math.floor(all_step / dataset.num_tasks)
            print("Interval", testing_interval)
            print("All_step", all_step)
            print("BATCH SIZE", batch_size_owm)
            print("epoch", epoch_owm)
            print("All_data", all_data)
            print("Tasks", dataset.num_tasks)
            exit()
            for current_step in range(all_step):
                if current_step > 0 and current_step % testing_interval == 0 and len(tasks.tasks) > 0:
                    start_temp = time.time()
                    print("Test at end of Task", current_step/testing_interval)
                    task_count = 0
                    for task in tasks.tasks:
                        task_count += 1
                        test_input_x = []
                        test_input_y = []
                        for c in task:
                            for x, y in zip(dataset.data.test.images[:], dataset.data.test.labels[:]):
                                if y == c:
                                    test_input_x.append(x)
                                    test_input_y.append(y)
                        test_input_y = to_categorical(test_input_y, num_classes=dataset.num_classes)
                        feed_dict = {
                            OWM.input_x: test_input_x,
                            OWM.input_y: test_input_y,
                        }
                        accu, loss = sess1.run([OWM.accuracy, OWM.loss], feed_dict)
                        print("Test:->>>[{:d}/{:d}] Task:{}, acc: {:.2f} % Replays: {}".format(task_count,
                                                                                               tasks.num_tasks, task,
                                                                                               accu * 100,
                                                                                               replay_buffer.num_replay[
                                                                                                   task_count - 1]))
                    testing_time += (time.time() - start_temp)
                    print()
                # TSR: Validation test for prior tasks
                if len(tasks.tasks) > 0:
                    task = queue.read()
                    feed_dict = {
                        OWM.input_x: [x[0] for x in validation_buffer.get_task_examples(task)],
                        OWM.input_y: [x[1] for x in validation_buffer.get_task_examples(task)],
                    }

                    _, _, predicted_validation_examples, logits = sess1.run(
                        [OWM.accuracy, OWM.loss, OWM.predicted_validation_examples, OWM.scores], feed_dict)
                    # TSR: Add logits to task's drift detector
                    logit_list = [logit[label] for (label, logit) in zip(validation_buffer.task_labels[task], logits)]
                    #for l in logit_list:
                    #    task_drift[i_val].add_element(i)
                    validation_buffer.task_drift[task].add_element(logit_list)
                    incorrect_examples = [validation_buffer.get_task_examples(task)[i] for i in np.where((predicted_validation_examples == False))[0]]
                    for i in range(len(incorrect_examples)):
                        incorrect_examples[i][1] = np.nonzero(incorrect_examples[i][1])[0][0]
                    for incorrect in incorrect_examples:
                        replay_buffer.add_example(incorrect)
                lamda = current_step/all_step
                batch_xs, batch_ys = dataset.data.train.next_batch(no_training_per_batch, shuffle=False)

                # Task Memory Buffer : Detect new tasks
                removed_indexes = []
                for i_ex in range(len(batch_xs)):
                    if not any(batch_ys[i_ex] in task for task in tasks.tasks):
                        tmb.add_instance([batch_xs[i_ex], batch_ys[i_ex]])
                        removed_indexes.append(i_ex)

                        if tmb.is_full():
                            if len(tasks.tasks) == 0:
                                tasks.add_task(tmb.most_common_class())
                                queue.add(len(tasks.tasks)-1)
                                common_class_list = tmb.instance_dict[tmb.most_common_class()]
                                for i in range(len(common_class_list)):
                                    common_class_list[i][1] = np.nonzero(common_class_list[i][1])[0][0]
                                validation_buffer.add_examples(common_class_list)
                            else:
                                best_task, new_task = tmb.best_task(sess1, OWM, validation_buffer.task_examples)
                                if not new_task:
                                    tasks.add_class_to_task(tmb.most_common_class(), best_task)
                                else:
                                    tasks.add_task(tmb.most_common_class())
                                    queue.add(len(tasks.tasks)-1)
                                    common_class_list = tmb.instance_dict[tmb.most_common_class()]
                                    for i in range(len(common_class_list)):
                                        common_class_list[i][1] = np.nonzero(common_class_list[i][1])[0][0]
                                    validation_buffer.add_examples(common_class_list)
                            tmb.empty()
                    else:
                        if random.random() < 0.10:
                            validation_buffer.add_example([batch_xs[i_ex], batch_ys[i_ex]])
                batch_xs = np.delete(batch_xs, removed_indexes, axis=0)
                batch_ys = np.delete(batch_ys, removed_indexes, axis=0)



                if len(batch_xs) > 0:
                    batch_incorrect_xs = np.empty(shape=(0, dataset.features))
                    batch_incorrect_ys = np.empty(shape=(0, dataset.num_classes))
                    for task in validation_buffer.task_drift:
                        # TSR: If task drift then add replay examples to batch
                        if current_step > 1 and validation_buffer.task_drift[task].detected_change() and replay_buffer.get_task_examples(task):
                            # TSR: Get batch of incorrect examples
                            batch_incorrect_xs = np.array([x[0] for x in replay_buffer.get_task_examples(task)])
                            batch_incorrect_ys = np.array([x[1] for x in replay_buffer.get_task_examples(task)])
                            p = np.random.permutation(min(self.no_ec_per_batch, len(batch_incorrect_xs)))
                            batch_incorrect_xs = batch_incorrect_xs[p]
                            batch_incorrect_ys = batch_incorrect_ys[p]
                            replay_buffer.num_replay[task] += len(batch_incorrect_xs)

                    # Combine training batch and incorrect batch to get full batch
                    batch_xs = np.vstack([batch_xs, batch_incorrect_xs])
                    batch_ys = np.vstack([to_categorical(batch_ys, num_classes=dataset.num_classes), batch_incorrect_ys])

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
                        OWM.input_x_validation_incorrect: batch_incorrect_xs,
                        OWM.input_y_validation_incorrect: batch_incorrect_ys,
                        OWM.lr_array: lr_arr,
                        OWM.alpha_array: alpha_arr,
                    }
                    acc, loss,  _, = sess1.run([OWM.accuracy, OWM.loss, OWM.back_forward], feed_dict,)
            end = time.time()
            #profiler.stop()
            #print(profiler.output_text(unicode=False, color=False))
            print("TRAINING END")
            print("Training time: {}".format(end - start - testing_time))
            print("Test on Previous Datasets:")
            task_count = 0
            for task in tasks.tasks:

                task_count += 1
                test_input_x = []
                test_input_y = []
                for c in task:
                    for x,y in zip(dataset.data.test.images[:],dataset.data.test.labels[:]):
                        if y == c:
                            test_input_x.append(x)
                            test_input_y.append(y)
                test_input_y = to_categorical(test_input_y, num_classes=dataset.num_classes)
                feed_dict = {
                    OWM.input_x: test_input_x,
                    OWM.input_y: test_input_y,
                }
                accu, loss = sess1.run([OWM.accuracy, OWM.loss], feed_dict)
                print("Test:->>>[{:d}/{:d}] Task:{}, acc: {:.2f} % Replays: {}".format(task_count, tasks.num_tasks, task, accu * 100, replay_buffer.num_replay[task_count-1]))
            # list_val_TFs = list(predicted_validation_examples)
            # # CC: Update variation counts
            # if i_val != j:
            #     for i_TF in range(len(list_val_TFs)):
            #         if list_val_TFs[i_TF] != prev_val_TFs[i_val][i_TF]:
            #             variation_counts[i_val][i_TF] += 1
            # else:
            #     variation_counts[j] = [0] * len(list_val_TFs)
            #
            # prev_val_TFs[i_val] = list_val_TFs
            # dict_incorrect_valid[i_val] = np.where((predicted_validation_examples == False))
            feed_dict = {
                OWM.input_x: dataset.data.test.images[:],
                OWM.input_y: to_categorical(dataset.data.test.labels[:], num_classes=dataset.num_classes),
            }
            accu, loss = sess1.run([OWM.accuracy, OWM.loss], feed_dict)
            print("Average Final Test Accuracy over all Tasks {:g} %\n".format(accu * 100))
            print(datetime.datetime.now(), "END")