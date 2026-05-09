import sys
import pytest
from unittest.mock import patch

from sports_betting.run import main

def test_cli_daily_args():
    """Verifica que el Global Market Scanner reciba correctamente los argumentos nuevos."""
    test_args = [
        "run.py",
        "--daily",
        "--days-ahead", "5",
        "--min-odds", "1.20",
        "--max-odds", "3.00",
        "--top-n", "15"
    ]
    with patch.object(sys, 'argv', test_args):
        with patch('sports_betting.run.cmd_daily') as mock_cmd_daily:
            mock_cmd_daily.return_value = 0
            exit_code = main()
            assert exit_code == 0
            
            mock_cmd_daily.assert_called_once()
            args = mock_cmd_daily.call_args[0][0]
            
            assert args.daily is True
            assert args.days_ahead == 5
            assert args.min_odds == 1.20
            assert args.max_odds == 3.00
            assert args.top_n == 15

def test_cli_daily_defaults():
    """Verifica que los defaults del Global Market Scanner se apliquen."""
    test_args = ["run.py", "--daily"]
    with patch.object(sys, 'argv', test_args):
        with patch('sports_betting.run.cmd_daily') as mock_cmd_daily:
            mock_cmd_daily.return_value = 0
            main()
            args = mock_cmd_daily.call_args[0][0]
            
            assert args.days_ahead == 1
            assert args.min_odds == 1.50
            assert args.max_odds == 10.0
            assert args.top_n == 10
