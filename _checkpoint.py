"""Download the published checkpoints into the standard PyTorch cache."""

import hashlib
import os
import sys
import tempfile
from http.client import HTTPException
from urllib.parse import urlsplit
from urllib.request import urlopen

import torch
from torch.utils import model_zoo

GITHUB_RELEASE = (
    'https://github.com/Res2Net/Res2Net-PretrainedModels/'
    'releases/download/imagenet-weights-v1/'
)
MODELSCOPE_RELEASE = (
    'https://modelscope.cn/models/ggasvn/Res2Net-PretrainedModels/resolve/master/'
)
ALIYUN_OSS = 'https://shanghuagao.oss-cn-beijing.aliyuncs.com/res2net/'
_DOWNLOAD_TIMEOUT = 15


def _cache_dir():
    if hasattr(torch, 'hub') and hasattr(torch.hub, 'get_dir'):
        return os.path.join(torch.hub.get_dir(), 'checkpoints')
    if model_zoo.load_url.__module__ == 'torch.hub':
        return os.path.join(torch.hub._get_torch_home(), 'checkpoints')
    torch_home = os.path.expanduser(os.getenv('TORCH_HOME', '~/.torch'))
    return os.getenv('TORCH_MODEL_ZOO', os.path.join(torch_home, 'models'))


def _download(url, destination, hash_prefix):
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(destination), delete=False) as output:
        try:
            with urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    output.write(chunk)
                    digest.update(chunk)
            if not digest.hexdigest().startswith(hash_prefix):
                raise OSError('Checkpoint SHA-256 does not match {}'.format(hash_prefix))
            output.close()
            os.replace(output.name, destination)
        finally:
            output.close()
            if os.path.exists(output.name):
                os.remove(output.name)


def load_checkpoint(url):
    if not url.startswith(GITHUB_RELEASE):
        return model_zoo.load_url(url)

    filename = os.path.basename(urlsplit(url).path)
    hash_prefix = os.path.splitext(filename)[0].rsplit('-', 1)[-1]
    model_dir = _cache_dir()
    destination = os.path.join(model_dir, filename)
    if not os.path.isfile(destination):
        os.makedirs(model_dir, exist_ok=True)
        sources = [url, MODELSCOPE_RELEASE + filename, ALIYUN_OSS + filename]
        for index, source in enumerate(sources):
            print('Downloading "{}" to {}'.format(source, destination), file=sys.stderr)
            try:
                _download(source, destination, hash_prefix)
                break
            except (OSError, HTTPException) as error:
                if index == len(sources) - 1:
                    raise
                print('Download failed ({}). Trying the next mirror.'.format(error), file=sys.stderr)
    return model_zoo.load_url(url, model_dir=model_dir, map_location='cpu')
