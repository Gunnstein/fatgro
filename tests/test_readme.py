import contextlib
import io
import re
import unittest
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


class TestReadme(unittest.TestCase):
    def test_examples_print_the_documented_output(self) -> None:
        """Run the examples in order and compare what they print with the comments."""
        blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
        self.assertGreater(len(blocks), 0)

        namespace = {"__name__": __name__}  # shared, some examples continue earlier ones
        for i, block in enumerate(blocks):
            if "matplotlib" in block:
                continue
            with self.subTest(example=i, first_line=block.splitlines()[0]):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    exec(block, namespace)
                comments = re.findall(r"# (.*)", block)
                for line in stdout.getvalue().splitlines():
                    self.assertIn(line, comments)


if __name__ == "__main__":
    unittest.main()
