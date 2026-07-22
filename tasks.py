class Tasks:
    def __init__(self):
        self.classes = []

        # task_map has mapping class -> task num

        self.task_map = {}
        self.tasks = []
        self.num_tasks = 0

    def add_task(self, new_class):
        self.tasks.append([new_class])
        self.task_map[new_class] = len(self.tasks)-1
        self.num_tasks += 1

    def add_class_to_task(self, new_class, task_num):
        self.tasks[task_num].append(new_class)
        self.task_map[new_class] = task_num