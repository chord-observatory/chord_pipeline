#!/bin/bash

# Set default values
venv_name="chord"
venv_path="./venv"
code_path="./venv/src"
ignore_system="false"
reset_env="false"
legacy_setup="false"
requirements_file="requirements.txt"

help_message="$(basename $0) [-n VENV_NAME] [-v VENV_PATH] [-e CODE_PATH] [-i] [-r] [-s] \n\n
                -n  \t Virtual environment name that will appear in your terminal prompt when activated. \n
                    \t\t Defaults to '$venv_name'. \n
                -v  \t Path where virtual environment will be installed. \n
                    \t\t Defaults to '$venv_path'. \n
                -e  \t Path where packages will be cloned for development. \n
                    \t\t Defaults to '$code_path'. \n
                -i  \t Ignore packages already installed on your system, i.e., install all dependencies. \n
                -r  \t Remove any existing virtual environment at VENV_PATH before creating a new one. \n
                -s  \t Use requirements_site_computers.txt instead of requirements.txt (for site computers). \n"

# Parse any options provided by user
while getopts 'hn:v:e:irls' OPTION; do
    case "$OPTION" in
        n)
            venv_name="($OPTARG)"
            ;;

        v)
            venv_path="$OPTARG"
            ;;

        e)
            code_path="$OPTARG"
            ;;

        i)
            ignore_system="true"
            ;;

        r)
            reset_env="true"
            ;;

        s)
            requirements_file="requirements_site_computers.txt"
            ;;

        h)
            echo -e $help_message >&2
            exit 1
            ;;

        ?)
            echo -e $help_message >&2
            exit 1
            ;;
    esac
done
shift "$(($OPTIND -1))"

# Stop at the first error
set -e

if ! command -v cargo > /dev/null; then
    echo "Rust (cargo) is needed to build wyvern: install it, or on the Alliance clusters 'module load rust'." >&2
    exit 1
fi

# Optionally remove existing environment
if ${reset_env} && [ -d "$venv_path" ]; then
    rm -rf "$venv_path"
fi

# Create the virtual environment
if ${ignore_system}; then
    virtualenv --prompt=$venv_name $venv_path
else
    virtualenv --system-site-packages --prompt=$venv_name $venv_path
fi
source $venv_path/bin/activate

# The build tools must be recent: caput needs setuptools >= 77, and the builds below use
# the ones of this environment (--no-build-isolation)
pip install -U "setuptools>=77" "packaging>=24.2" trove-classifiers

# wyvern (needed by draco) is written in Rust. It is built on its own, as its build tool
# (maturin) is only available with build isolation. Not the wyvern package of PyPI.
pip install --no-deps "wyvern @ git+https://github.com/radiocosmology/wyvern.git#subdirectory=bindings/python"

# scikit-image (needed by draco) needs tifffile. The legacy resolver used below takes the
# newest version, even if it doesn't support this Python, so install it first.
pip install scikit-image

# Install the packages
mkdir -p $code_path
pip install --use-deprecated=legacy-resolver Cython
if ${ignore_system}; then
    pip install --use-deprecated=legacy-resolver --src $code_path -r $requirements_file
else
    pip install --no-build-isolation --use-deprecated=legacy-resolver --src $code_path -r $requirements_file
fi

# Install this package (modern by default; legacy option retained for compatibility)
if ${ignore_system}; then
    pip install --use-deprecated=legacy-resolver -e .
else
    pip install --no-build-isolation --use-deprecated=legacy-resolver -e .
fi
