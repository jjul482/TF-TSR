import numpy as np
from tensorflow.keras.utils import to_categorical
class TMB:
    def __init__(self, max_size, num_classes, delta):
        self.max_size = max_size
        self.instance_dict = {}
        self.num_classes = num_classes
        self.delta = delta

    def add_instance(self, instance):
        y = instance[1]
        instance[1] = to_categorical(instance[1], num_classes=self.num_classes)
        if y in self.instance_dict:
            self.instance_dict[y].append(instance)
        else:
            self.instance_dict[y] = [instance]

    def empty(self):
        self.instance_dict = {}

    def is_full(self):
        return self.max_size <= sum(len(self.instance_dict[i]) for i in self.instance_dict)

    def most_common_class(self):
        return max(self.instance_dict, key=lambda y: len(self.instance_dict[y]))

    def class_distance(self, feature_extractor, OWM, dc, dt):
        expected_loss = 0
        f1 = []
        f2 = []
        for ex_dc, ex_dt in zip(dc, dt[:len(dc)]):
            feed_dict = {
                OWM.input_x: np.expand_dims(ex_dc[0], axis=0),
                OWM.input_y: np.expand_dims(ex_dc[1], axis=0),
            }
            _, _, _, feature_vectors = feature_extractor.run(
                [OWM.accuracy, OWM.loss, OWM.predicted_validation_examples, OWM.scores], feed_dict)
            f1.append(np.mean(feature_vectors))

            feed_dict = {
                OWM.input_x: np.expand_dims(ex_dt[0], axis=0),
                OWM.input_y: np.expand_dims(ex_dt[1], axis=0),
            }
            _, _, _, target_feature_vectors = feature_extractor.run(
                [OWM.accuracy, OWM.loss, OWM.predicted_validation_examples, OWM.scores], feed_dict)
            f2.append(np.mean(target_feature_vectors))
            expected_loss += np.mean(np.square(feature_vectors - target_feature_vectors))
        expected_loss /= len(dc)
        hoef = self.hoeffding(f1,f2)

        return (abs(expected_loss), hoef)
    
    def worst_task(self, feature_extractor, val_tasks):
        dc = self.instance_dict[self.most_common_class()]
        cd = []
        for task in val_tasks:
            dist = self.class_distance(feature_extractor, dc, task)
            cd.append(dist)
        return cd.index(max(cd))

    def best_task(self, feature_extractor, OWM, val_tasks):
        dc = self.instance_dict[self.most_common_class()]
        cd = []
        hoeff_drift = []
        for task in val_tasks:
            dist = self.class_distance(feature_extractor, OWM, dc, val_tasks[task])
            cd.append(dist[0])
            hoeff_drift.append(dist[1])
        return (cd.index(min(cd)), hoeff_drift[cd.index(min(cd))])
    
    def hoeffding(self, f1, f2):
        n0 = len(f1)
        n1 = len(f2)
        #abs_value = 1. * ((np.mean(f1)/n0) - (np.mean(f2)/n1))
        abs_value = 1. * ((np.sum(f1)/n0) - (np.sum(f2)/n1))

        n = n0 + n1
        v = np.var([f1, f2])
        m = (1. / n0) + (1. / n1)

        dd = np.log10(2*np.log10(n)/self.delta) # ln(2/delta)
        epsilon = np.sqrt(2 * m * v * dd) + 1. * 2 / 3 * dd * m
        return np.absolute(abs_value) > epsilon