#!/usr/bin/env python3
# Copyright      2025  Xiaomi Corp.        (authors: Fangjun Kuang)

from torch import nn

import adaptor
import torch_model


class Nano(nn.Module):
    def __init__(self, vocab_size: int = 60515):
        super().__init__()
        self.audio_encoder = torch_model.SenseVoiceEncoderSmall()
        self.ctc_decoder = adaptor.Transformer()
        self.audio_adaptor = adaptor.Transformer(llm_dim=1024, n_layer=2)
        # blank is 60514, i.e., the last token id
        self.ctc = torch_model.CTC(
            odim=vocab_size,
            encoder_output_size=self.audio_encoder.output_size,
        )

    def forward(self, x, input_lengths):
        """
        Args:
          x: (N, T, C)
        Returns:
          - logits: (N, T, vocab_size)
        """
        encoder_out, encoder_out_lens = self.audio_encoder(x, input_lengths)
        adaptor_encoder_out, adaptor_encoder_out_lens = self.audio_adaptor(encoder_out, encoder_out_lens)
        ctc_encoder_out, ctc_encoder_out_lengths = self.ctc_decoder(encoder_out, encoder_out_lens)

        # assert ctc_encoder_out_lengths == adaptor_encoder_out_lens, (ctc_encoder_out_lengths, adaptor_encoder_out_lens)
        ctc_logits = self.ctc.ctc_lo(ctc_encoder_out)
        return adaptor_encoder_out, ctc_encoder_out, ctc_logits, adaptor_encoder_out_lens
