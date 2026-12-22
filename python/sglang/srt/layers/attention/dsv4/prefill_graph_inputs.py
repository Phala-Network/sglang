"""Row inputs that prefill work kept inside a breakable CUDA graph reads by address."""

import msgspec
import torch


class PrefillGraphInputs(msgspec.Struct, frozen=True):
    """One bucket's view of buffers all buckets share, as they replay one at a time.
    ``refresh`` must run before each replay: kernels run over every bucket row, so
    padding rows need inputs that are safe to read and outputs that are zeroed."""

    # [rows] bool, True past the live rows.
    padding: torch.Tensor
    # [rows, window] and [rows] int32 for paged attention; None where attention
    # stays at an eager break.
    swa_page_indices: torch.Tensor | None = None
    swa_topk_lengths: torch.Tensor | None = None
    # Compressor and candidate indexer projections run in the graph too.
    captures_projections: bool = False

    @property
    def captures_attention(self) -> bool:
        return self.swa_page_indices is not None

    def leading_rows(
        self, rows: int, *, attention: bool, projections: bool
    ) -> "PrefillGraphInputs":
        return PrefillGraphInputs(
            padding=self.padding[:rows],
            swa_page_indices=self.swa_page_indices[:rows] if attention else None,
            swa_topk_lengths=self.swa_topk_lengths[:rows] if attention else None,
            captures_projections=projections,
        )

    def refresh(
        self,
        *,
        live_rows: int,
        swa_page_indices: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
    ) -> None:
        assert 0 <= live_rows <= self.padding.shape[0]
        self.padding[:live_rows].fill_(False)
        self.padding[live_rows:].fill_(True)
        if not self.captures_attention:
            return
        assert swa_page_indices.shape == self.swa_page_indices.shape
        self.swa_page_indices[:live_rows].copy_(swa_page_indices[:live_rows])
        self.swa_topk_lengths[:live_rows].copy_(swa_topk_lengths[:live_rows])
        # Slot 0 is the pool's dummy slot. FlashMLA skips only an index of -1 and
        # checks no upper bound, so a padding row must name a real slot.
        self.swa_page_indices[live_rows:].zero_()
        self.swa_topk_lengths[live_rows:].fill_(1)

    def empty_padding_indices_(self, page_indices: torch.Tensor) -> None:
        """Leaves padding rows no compressed KV to read: the captured top-k selects
        slots of the last live request for them, and eager breaks skip them."""
        page_indices.masked_fill_(self.padding[:, None], -1)

    def zero_padding_(self, output: torch.Tensor) -> torch.Tensor:
        """Clears padding rows, NaN included, whatever they computed."""
        shape = (-1,) + (1,) * (output.dim() - 1)
        return output.masked_fill_(self.padding.view(shape), 0)


def allocate_prefill_graph_inputs(
    *, rows: int, attention_rows: int, swa_width: int, device: torch.device
) -> PrefillGraphInputs:
    zeros = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=device)
    return PrefillGraphInputs(
        padding=zeros(rows, dtype=torch.bool),
        swa_page_indices=zeros(attention_rows, swa_width, dtype=torch.int32),
        swa_topk_lengths=zeros(attention_rows, dtype=torch.int32),
    )
