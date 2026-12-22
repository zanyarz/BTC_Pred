"""Shared single-expert selection for fresh individual live sessions."""
import sys


def choose_individual(experts):
    if not experts:
        raise ValueError('No usable completed offline models')
    if not sys.stdin.isatty():
        if len(experts) == 1:
            return experts[0]
        raise ValueError('Specify --model-id for non-interactive model selection')
    print('Available trained forecasting models:')
    for i, expert in enumerate(experts, 1):
        print(f'{i}. {expert.id} | {expert.cfg.horizon}m')
    while True:
        choice = input('Model number [1]: ').strip() or '1'
        try:
            index = int(choice)
        except ValueError:
            index = 0
        if 1 <= index <= len(experts):
            selected = experts[index-1]
            print(f'Selected model: {selected.id}')
            return selected
        print('Invalid model number. Please try again.')
