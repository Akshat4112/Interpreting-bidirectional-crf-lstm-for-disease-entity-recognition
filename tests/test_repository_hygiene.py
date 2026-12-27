from pathlib import PurePosixPath
import subprocess
import unittest


class RepositoryHygieneTests(unittest.TestCase):
    def test_no_tracked_runtime_artifacts(self):
        tracked = subprocess.check_output(['git','ls-files','-z'],text=True).split('\0')
        invalid = []
        for name in filter(None,tracked):
            parts = PurePosixPath(name).parts
            if (any(part in {'__pycache__','.ipynb_checkpoints','wandb'} for part in parts)
                    or name.endswith(('.pyc','.pyo','.h5','.keras')) or name=='keras-contrib'):
                invalid.append(name)
        self.assertEqual(invalid,[],f'Generated artifacts tracked: {invalid}')


if __name__ == '__main__':
    unittest.main()
