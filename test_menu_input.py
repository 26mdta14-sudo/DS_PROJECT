import unittest
from unittest.mock import patch

import phase1


class TestMenuInput(unittest.TestCase):
    @patch("builtins.input", side_effect=["abc", "7"])
    def test_read_menu_choice_retries_invalid_input(self, mock_input):
        self.assertEqual(phase1.read_menu_choice("Enter your choice: "), 7)


if __name__ == "__main__":
    unittest.main()
