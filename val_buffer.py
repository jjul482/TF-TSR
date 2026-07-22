from KSWIN import KSWIN
from tensorflow.keras.utils import to_categorical

class ValBuffer:
    def __init__(self, tasks, max_task_size, alpha, num_classes):
        self.tasks = tasks
        self.task_examples = {}
        self.task_labels = {}
        self.max_task_size = max_task_size
        self.task_drift = {}
        self.alpha = alpha
        self.num_classes = num_classes

    def add_example(self, example):
        label = example[1]
        task_index = self.tasks.task_map[label]
        example[1] = to_categorical(example[1], num_classes=self.num_classes)
        if task_index not in self.task_examples:
            self.task_examples[task_index] = [example]
            self.task_labels[task_index] = [label]
            self.task_drift[task_index] = KSWIN(alpha=self.alpha)
        else:
            self.task_examples[task_index].append(example)
            self.task_labels[task_index].append(label)
            if len(self.task_examples[task_index]) > self.max_task_size:
                self.task_examples[task_index].pop(0)
                self.task_labels[task_index].pop(0)

    def add_examples(self, examples):
        label = examples[0][1]
        for i in range(len(examples)):
            examples[i][1] = to_categorical(examples[i][1], num_classes=self.num_classes)
        task_index = self.tasks.task_map[label]
        if task_index not in self.task_examples:
            self.task_examples[task_index] = examples[:min(len(examples), self.max_task_size)]
            self.task_labels[task_index] = [label] * min(len(examples), self.max_task_size)
            self.task_drift[task_index] = KSWIN(alpha=self.alpha)

    def get_task_examples(self, task):
        return self.task_examples[task]

    def task_list(self):
        return self.tasks.tasks

