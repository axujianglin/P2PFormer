"""Start with ``python -m service`` to initialize CUDA before native dependencies."""
from importlib import import_module
import sys

from .config import ServiceSettings


def initialize_device(device: str) -> None:
    """Match the early CUDA allocation verified on the Linux deployment.

    Do not import the HTTP application, geometry stack or model extensions
    until CUDA initialization has completed. CPU startup needs no warmup.
    This is a startup-order workaround, not a CUDA compatibility check.
    """
    if not device.lower().startswith('cuda'):
        return
    import torch

    print('Initializing device: ' + device, flush=True)
    probe = torch.ones(1, device=device)
    torch.cuda.synchronize(device)
    print('CUDA initialized: ' + str(probe.item()), flush=True)
    del probe


def report_configuration(settings) -> None:
    from .fusion import FUSION_BUILD

    diagnostics = settings.batch_diagnostics_dir
    print(f"Service configuration fusion_build={FUSION_BUILD} "
          f"fusion_policy={settings.batch_fusion_policy} "
          f"batch_audit={'enabled' if diagnostics else 'disabled'} "
          f"batch_audit_directory={diagnostics.resolve() if diagnostics else '-'} "
          f"batch_audit_max_bytes={settings.batch_diagnostics_bytes}", flush=True)


def run_service() -> None:
    settings = ServiceSettings.from_env()
    initialize_device(settings.device)
    # A late import is essential: app construction imports native geometry
    # libraries, and model startup subsequently imports MMCV extensions.
    application = import_module('.app', package='service')
    report_configuration(settings)
    application.main()


def main() -> int:
    from .runtime_log import RUNTIME_LOG, RuntimeLogError, run_logged

    try:
        return run_logged([sys.executable, "-u", "-X", "utf8", "-X", "faulthandler", "-c",
                           "import sys; sys.path.insert(0, sys.argv[1]); "
                           "from service.runtime_log import watch_windows_shutdown; watch_windows_shutdown(); "
                           "from service.__main__ import run_service; run_service()",
                           str(RUNTIME_LOG.parent)])
    except RuntimeLogError as exc:
        print(f"Service startup/runtime error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
