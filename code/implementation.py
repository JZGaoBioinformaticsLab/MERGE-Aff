"""Version boundary for corrected features and retrained checkpoints."""

IMPLEMENTATION_VERSION = 'MERGEAff_v2_06_09'


def require_current_checkpoint(checkpoint):
    version = checkpoint.get('implementation_version')
    if version != IMPLEMENTATION_VERSION:
        raise ValueError(
            f'Checkpoint implementation {version!r} is incompatible with '
            f'{IMPLEMENTATION_VERSION}. Use a newly trained checkpoint. '
            'Reproduce the original model with the original code and cache.'
        )
