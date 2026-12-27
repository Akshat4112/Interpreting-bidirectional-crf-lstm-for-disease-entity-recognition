'''Legacy two-column preprocessing API. Author: Akshat Gupta.'''


class Preprocess:
    def __init__(self):
        self.data = []

    def text_to_data(self, filepath):
        # A read replaces the previous split: train/test stay independent.
        with open(filepath, encoding="utf-8") as source:
            data = list(source)
        self.filepath = filepath
        self.data = data

    def preprocess_data(self):
        words, tags = [], []
        for line_number, line in enumerate(self.data, 1):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2 or not all(fields):
                raise ValueError(f"Expected token<TAB>tag on line {line_number}")
            words.append(fields[0])
            tags.append(fields[1] + "\n")
        return words, tags
