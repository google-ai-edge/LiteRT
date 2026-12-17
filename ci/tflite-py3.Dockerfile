FROM us-docker.pkg.dev/ml-oss-artifacts-published/ml-public-container/ml-build@sha256:b2c17f237085d2c4da3934d5b1a3e0c776e032a1e6720050d4fd64b99384e449
RUN apt-get update && apt-get install -y --no-install-recommends libc++-18-dev libc++abi-18-dev llvm-18 clang-18

# Install pyenv and pre-compile Python 3.12
RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl-dev build-essential libbz2-dev libncurses5-dev libncursesw5-dev \
    libffi-dev libreadline-dev libsqlite3-dev liblzma-dev zlib1g-dev git curl

ENV PYENV_ROOT /pyenv
ENV PATH $PYENV_ROOT/shims:$PYENV_ROOT/bin:$PATH
RUN git clone https://github.com/pyenv/pyenv.git $PYENV_ROOT && \
    pyenv install -s 3.12 && \
    pyenv global 3.12