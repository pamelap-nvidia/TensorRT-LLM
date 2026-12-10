# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side policy layer of Praxis-1: rigs, context stream, sessions, window assembly and the sampler.

It holds no model code and imports only numpy and torch. A pipeline builds one
:class:`~.episode.PraxisPolicy` from the checkpoint layout (:class:`~.settings.PolicyLayout`) and its
injected video encoder, text encoder and DiT velocity, keeps episodes in a :class:`~.sessions.SessionTable`
and calls :meth:`~.episode.PraxisEpisode.step` once per request.

Keep this module free of imports: callers import the submodules they use.
"""
