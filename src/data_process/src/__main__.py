# Allow the src module to be run as a CLI tool

from .cli import main
import sys

if __name__ == '__main__':
    sys.exit(main())
