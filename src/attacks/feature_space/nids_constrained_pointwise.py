"""Constrained random initialization + Pointwise, Brockmann et al., LCN 2025 §IV-C/E.

Original mechanism: obtain a successful decision-query candidate, try reverting
changed features, then binary-search remaining numeric perturbations (Pointwise
is a minimizer and cannot initialize its own adversarial example).
Mandatory NIDS changes: all decisions use the *independently trained surrogate*;
physical float64 packets, ordered T=20 masks, original-DIR/immutable fields and
canonical forward float32 encoding constrain every proposal. The independent
post-generation gatekeeper retains final admission authority.
Unverified: original code's CICIDS flow-feature sampling law does not directly
specify a probability measure for six heterogeneous packet features. The
packet-local coordinate subset and integer lattice are declared adaptations;
continuous values use source-consistent uniform constrained initialization,
not a claim of bitwise author-code parity. The source's ten-query initial cap is a study setting, not a wire limit.
Role: per-record surrogate-decision transfer attack; flat and sequence inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from attacks.base import FeatureSpaceAttack
from attacks.result import AttackResult
from core.dual_representation import encode_normalized32, layout, stats_views
from core.registry import register_attack
from constraints.rules import DirectionalImmutabilityRule, RuleSet
from constraints.budget import FinalAttackBudget, check_final_budget
from core.packet_schema import validate_clean_window
from models.wrapper import PyTorchModelWrapper


def _pointwise_source_candidate_valid(candidate: np.ndarray, reference: np.ndarray,
                                      occupied: np.ndarray, applicable: np.ndarray,
                                      feature_names: tuple[str, ...],
                                      source_rules: RuleSet) -> bool:
    """Local query prefilter, not independent post-generation admission."""
    try:
        validate_clean_window(candidate[0], occupied[0], applicable[0])
    except ValueError:
        return False
    if np.any((candidate.view(np.uint64) != reference.view(np.uint64)) & ~applicable):
        return False
    accepted, _ = source_rules.evaluate(candidate, feature_names,
                                         valid_mask=occupied, original=reference)
    return bool(accepted[0])


@dataclass
@register_attack('nids_constrained_pointwise')
class NIDSConstrainedPointwiseAttack(FeatureSpaceAttack):
    """Budgeted decision search followed by conservative sparse refinement.

    Candidates are authoritative physical float64; no inverse transformation of
    the rounded float32 clean model input occurs. Local proposal validation is
    NOT substituted for the independent, post-finalizer feasibility gate.
    """

    operates_on_physical_features = True
    hard_budget_norm = 'linf'
    query_based = True
    requires_gradients = False
    attack_name = 'nids_constrained_pointwise'

    epsilon: float = 0.03
    max_queries: int = 1000
    init_queries: int = 10
    binary_steps: int = 10
    target_label: int = 0
    # Experimental Brockmann-inspired packet adaptation. None preserves the
    # existing native and full-legal-support treatments unchanged.
    relative_init_fraction: float | None = None
    feature_names: tuple[str, ...] = ()
    immutable_features: tuple[str, ...] = ()

    def _eligible_coordinates(self, original: np.ndarray, valid_mask: np.ndarray | None,
                              source_applicable: np.ndarray) -> np.ndarray:
        """Select occupied, protocol-applicable coordinates allowed by the fixed threat model."""
        b, t, f = layout(original, self.feature_names)
        names = tuple(str(v).upper() for v in self.feature_names)
        protected = {str(x).upper() for x in self.immutable_features} | {'DIR','FLG','FEAT_PAD_MASK'}
        editable = np.array([name not in protected for name in names], dtype=bool)
        mask = np.broadcast_to(editable, (b,t,f)).copy()
        if source_applicable.dtype != np.bool_ or source_applicable.shape != (b,t,f):
            raise ValueError('Pointwise requires source-bound Boolean field applicability')
        mask &= source_applicable
        if valid_mask is not None:
            valid = np.asarray(valid_mask, dtype=bool)
            if valid.shape != (b,t):
                raise ValueError('Pointwise valid_mask does not match packet topology')
            mask &= valid[:,:,None]
        if 'DIR' in names:
            # Preserve the conservative DIR-conditional restriction; DIR is not ownership evidence.
            mask &= (~np.isclose(original.reshape(b,t,f)[...,names.index('DIR')],
                                      1., atol=1e-2, rtol=0.))[:,:,None]
        return mask.reshape(original.shape)

    def generate(self, x: Any, y: Any, **kwargs: Any) -> AttackResult:
        """Query surrogate decisions only, counting every evaluated record.

        Init failure produces an unchanged physical candidate. Pointwise acts
        only on a verified successful *surrogate* start and does not query the
        evaluation target or declare the independent target's final success.
        """
        source = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        if source.dtype != np.float64:
            raise TypeError('Pointwise physical generator requires authoritative float64 input')
        if source.ndim not in (2,3):
            raise ValueError('Pointwise expects flat or masked packet-sequence input')
        if not (0 < self.epsilon <= 1) or not (1 <= self.init_queries) or self.max_queries < 1:
            raise ValueError('Pointwise requires positive epsilon, init_queries and query limit')
        if self.binary_steps < 0:
            raise ValueError('Pointwise binary_steps must be nonnegative')
        # Optional saved-seed variant is an explicitly separate hybrid, not a
        # replacement for the accepted random10 initialization baseline.
        seeds = kwargs.get('_pointwise_starting_candidates')
        seeded = seeds is not None
        if seeded and self.relative_init_fraction is not None:
            raise ValueError('Saved-seed Pointwise does not implement the source-relative policy')
        relative_fraction = self.relative_init_fraction
        if relative_fraction is not None:
            if (self.budget_mode != 'unbounded' or isinstance(relative_fraction, bool)
                    or not isinstance(relative_fraction, (int, float))
                    or not np.isfinite(relative_fraction)
                    or not 0 < relative_fraction <= 1):
                raise ValueError('Packet-relative Pointwise requires unbounded mode and 0 < fraction <= 1')
        if kwargs.get('normalization_mean') is None or kwargs.get('normalization_std') is None:
            raise ValueError('Pointwise requires the authoritative surrogate normalization domain')
        mean, std = kwargs['normalization_mean'], kwargs['normalization_std']
        _, time_steps, f = layout(source, self.feature_names)
        if time_steps != 20 or kwargs.get("valid_mask") is None:
            raise ValueError("Pointwise requires fixed T=20 and an authoritative valid_mask")
        _, sigma = stats_views(source, self.feature_names, mean, std)
        b, t, _ = layout(source, self.feature_names)
        sigma = np.broadcast_to(sigma, (b,t,f)).reshape(source.shape)
        bound = sigma * float(self.epsilon)
        valid_mask = kwargs.get('valid_mask')
        if kwargs.get('_source_applicable') is None:
            raise ValueError('EVIDENCE_HOLD: Pointwise requires source-attested applicability')
        source_applicable = np.asarray(kwargs['_source_applicable'])
        mutable = self._eligible_coordinates(source, valid_mask, source_applicable)
        original = source.copy()
        adv = source.copy()
        n = len(source)
        if seeded:
            if not isinstance(seeds, np.ndarray) or seeds.dtype != np.float64 or seeds.shape != source.shape:
                raise ValueError('Pointwise starting candidates require aligned physical float64')
            if not np.isfinite(seeds).all():
                raise ValueError('Pointwise starting candidates contain nonfinite values')
            seed_admitted = np.asarray(kwargs.get('_pointwise_seed_admitted'))
            previous_queries = np.asarray(kwargs.get('_pointwise_seed_queries'))
            if (seed_admitted.dtype != np.bool_ or seed_admitted.shape != (n,)
                    or previous_queries.dtype != np.int64 or previous_queries.shape != (n,)
                    or np.any(previous_queries < 0)):
                raise ValueError('Saved-seed admission/query attribution is required per source')
            provider = kwargs.get('_pointwise_seed_provider')
            if provider not in {'a2pm', 'nids_gan'}:
                raise ValueError('Unregistered Pointwise starting provider')
        else:
            previous_queries = np.zeros(n, dtype=np.int64)
            seed_admitted = np.zeros(n, dtype=bool)
            provider = None
        seeded_budget_compatible = np.zeros(n, dtype=bool)
        seeded_outside_budget = np.zeros(n, dtype=bool)
        seeded_final_feasible = np.zeros(n, dtype=bool)
        # Under native mode an emitted seed refinement must enter epsilon;
        # unbounded mode retains a surrogate-confirmed physical minimizer.
        # Neither mode overrides independent gatekeeper admission.
        best_feasible: list[np.ndarray | None] = [None] * n
        seeded_surrogate_benign = np.zeros(n, dtype=bool)
        seed_verification_queries = np.zeros(n, dtype=np.int64)
        seeded_changed = np.zeros(n, dtype=bool)
        seeded_over_query_cap = np.zeros(n, dtype=bool)
        calls = np.zeros(n, dtype=np.int64)
        success = np.zeros(n, dtype=bool)
        attempted = np.zeros(n, dtype=bool)
        clean_surrogate_benign = np.zeros(n, dtype=bool)
        initializer_nonzero_draws = np.zeros(n, dtype=np.int64)
        initializer_surrogate_queries = np.zeros(n, dtype=np.int64)
        rng = np.random.default_rng(int(kwargs.get('seed', 0)))
        labels = np.asarray(y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y).reshape(-1)
        if labels.size != n:
            raise ValueError('Pointwise labels and physical inputs differ in batch length')
        names = tuple(str(z).upper() for z in self.feature_names)
        feature_type = np.array([z for z in names])
        mutable_flat = mutable.reshape(n,-1)
        original_flat = original.reshape(n,-1)
        adv_flat = adv.reshape(n,-1)
        bound_flat = bound.reshape(n,-1)
        # For a source value of zero, a purely relative cap permits no change.
        # This is intentional and prevents inventing an absolute exception.
        relative_flat = (np.abs(original_flat) * float(relative_fraction)
                         if relative_fraction is not None else None)
        # Clipping is an attack proposal restriction; authoritative lattice,
        # restoration and final canonical encoding remain owned by the finalizer.
        ranges = {str(k).upper(): tuple(v) for k,v in self.clip_ranges.items()}
        coords_type = np.tile(feature_type, t)
        source_rules = RuleSet((DirectionalImmutabilityRule(),))
        mask_np = np.asarray(valid_mask, dtype=bool)

        def propose(i: int, base: np.ndarray, j: int, candidate_value: float) -> np.ndarray | None:
            new = base.copy()
            key = str(coords_type[j])
            if key in ranges:
                lo,hi = ranges[key]
                candidate_value = float(np.clip(candidate_value,lo,hi))
            if key in {'PL','WIN','TTL'}:
                candidate_value = float(np.rint(candidate_value))
            if key == 'IAT' and candidate_value < 0:
                return None
            if not np.isfinite(candidate_value):
                return None
            if not seeded and self.budget_mode == 'native' and abs(candidate_value - original_flat[i,j]) > bound_flat[i,j] + 1e-12 * max(1.,bound_flat[i,j]):
                return None
            # Enforce the relative cap *after* discrete rounding, on the actual
            # packet value that will be passed to the surrogate and finalizer.
            if relative_flat is not None and abs(candidate_value - original_flat[i,j]) > relative_flat[i,j]:
                return None
            new[j] = candidate_value
            if new[j] == base[j]:
                return None
            return new

        def ask(i: int, proposal: np.ndarray) -> bool:
            # Use the existing physical rules to prefilter each query; this is
            # not an independent admission verdict. The final evaluator gate
            # still evaluates all generated candidates after finalization.
            candidate = proposal.reshape(1,t,f)
            reference = original_flat[i].reshape(1,t,f)
            if not _pointwise_source_candidate_valid(
                    candidate, reference, mask_np[i:i+1], source_applicable[i:i+1],
                    self.feature_names, source_rules):
                return False
            # Surrogate sees exactly the forward-encoded candidate; caller
            # counts this even if it fails or does not improve the attack.
            shaped = proposal.reshape((1,) + tuple(original.shape[1:]))
            model_input = encode_normalized32(shaped, self.feature_names, mean, std)
            model = self._require_model()
            # Each source decision evaluates one record, so a sequence surrogate
            # needs that record's exact occupancy rather than the engine batch.
            prediction = np.asarray(
                model.predict(model_input, valid_mask=mask_np[i:i+1])
                if isinstance(model, PyTorchModelWrapper) else model.predict(model_input)
            ).reshape(-1)
            if prediction.size != 1:
                raise ValueError('Pointwise surrogate returned an invalid decision batch')
            calls[i] += 1
            benign = int(prediction[0]) == int(self.target_label)
            if benign and seeded and (self.budget_mode == 'unbounded' or bool(check_final_budget(
                    shaped, original[i:i+1], self.feature_names,
                    FinalAttackBudget('linf', self.epsilon), mean, std)[0])):
                current = best_feasible[i]
                # Prefer fewer changed physical coordinates, then lower
                # normalized L2 distance; both compared to the same source.
                def cost(values: np.ndarray) -> tuple[int, float]:
                    changed = int(np.count_nonzero(values.view('u8') != original_flat[i].view('u8')))
                    distance = float(np.sum(np.square((values - original_flat[i]) /
                                                       sigma.reshape(n, -1)[i])))
                    return changed, distance
                if current is None or cost(proposal) < cost(current):
                    best_feasible[i] = proposal.copy()
            return benign

        # The saved seed's queries happened in the earlier provider stage.
        # They reduce the remaining composite query budget, but are never
        # misreported as inference calls in this evaluator invocation.
        for i in range(n):
            if previous_queries[i] >= self.max_queries:
                seeded_over_query_cap[i] = seeded
                continue
            baseline_decision = ask(i, original_flat[i])
            if baseline_decision:
                # No changed candidate was generated: a clean sample already
                # benign to the surrogate is NOT a successful Pointwise attack.
                clean_surrogate_benign[i] = True
                continue
            if labels[i] == self.target_label:
                continue  # benign is not eligible for benign-target attack
            cols = np.flatnonzero(mutable_flat[i])
            if cols.size == 0:
                continue
            if seeded:
                # The provider seed is source-bound and gate-admitted. Native
                # final epsilon is enforced when selecting refined outputs;
                # unbounded mode has no numerical norm cap.
                # Surrogate verification is independent of RF outcomes.
                if not seed_admitted[i]:
                    continue
                candidate = np.asarray(seeds[i]).reshape(-1).copy()
                changed = candidate.view('u8') != original_flat[i].view('u8')
                seeded_changed[i] = bool(np.any(changed))
                if not seeded_changed[i] or np.any(changed & ~mutable_flat[i]):
                    continue
                if not _pointwise_source_candidate_valid(
                        candidate.reshape(1,t,f), original_flat[i].reshape(1,t,f),
                        mask_np[i:i+1], source_applicable[i:i+1], self.feature_names, source_rules):
                    continue
                if self.budget_mode == 'native':
                    seed_within = bool(check_final_budget(
                        candidate.reshape((1,) + tuple(original.shape[1:])), original[i:i+1],
                        self.feature_names, FinalAttackBudget('linf', self.epsilon), mean, std)[0])
                    seeded_budget_compatible[i] = seed_within
                    seeded_outside_budget[i] = not seed_within
                if int(previous_queries[i] + calls[i]) >= self.max_queries:
                    seeded_over_query_cap[i] = True
                    continue
                before_queries = calls[i]
                initialized = ask(i, candidate)
                seed_verification_queries[i] = calls[i] - before_queries
                if not initialized:
                    continue
                seeded_surrogate_benign[i] = True
                adv_flat[i] = candidate
                success[i] = True
            else:
                # Stage 1: accepted constrained randomized initialization.
                init_limit = min(self.init_queries, self.max_queries - int(calls[i]))
                for _ in range(init_limit):
                    proposal = original_flat[i].copy()
                    rng.shuffle(cols)
                    # Subset size is a local packet-feature sampling decision; the
                    # LCN's half-range on its flow schema is not a packet-wire bound.
                    count = int(rng.integers(1, cols.size + 1))
                    for j in cols[:count]:
                        # Brockmann et al. initialize uniformly *within* each admissible
                        # feature interval, not only on its epsilon-ball endpoints.
                        # Integer packet attributes still pass through the wire lattice.
                        key = str(coords_type[j])
                        low = float(original_flat[i,j] - bound_flat[i,j])
                        high = float(original_flat[i,j] + bound_flat[i,j])
                        if self.budget_mode == 'unbounded':
                            # Existing legal packet support; optionally intersect
                            # it with the per-source, per-coordinate relative cap.
                            low, high = map(float, ranges[key])
                            high = min(high, {'PL':1500., 'WIN':65535., 'TTL':255., 'IAT':np.inf}[key])
                            if relative_flat is not None:
                                center = float(original_flat[i,j])
                                radius = float(relative_flat[i,j])
                                low, high = max(low, center - radius), min(high, center + radius)
                        if key in ranges:
                            low = max(low, float(ranges[key][0]))
                            high = min(high, float(ranges[key][1]))
                        if key == 'IAT':
                            low = max(low, 0.)
                        if low >= high:
                            continue
                        candidate = propose(i, proposal, int(j), float(rng.uniform(low, high)))
                        if candidate is not None:
                            proposal = candidate
                    if np.array_equal(proposal.view(np.uint64), original_flat[i].view(np.uint64)):
                        continue
                    initializer_nonzero_draws[i] += 1
                    before_queries = calls[i]
                    initialized = ask(i, proposal)
                    initializer_surrogate_queries[i] += calls[i] - before_queries
                    if initialized:
                        adv_flat[i] = proposal
                        success[i] = True
                        break
                    if calls[i] + previous_queries[i] >= self.max_queries:
                        break
            if not success[i]:
                continue
            attempted[i] = True
            # Repeat Pointwise coordinate removal and magnitude reduction until
            # neither operation improves the successful candidate, or queries run out.
            # binary_steps bounds a single coordinate's numerical search; it is
            # not treated as a claim about the original paper's iteration count.
            while calls[i] + previous_queries[i] < self.max_queries:
                improved = False
                different = np.flatnonzero(adv_flat[i].view('u8') != original_flat[i].view('u8'))
                rng.shuffle(different)
                for j in different:
                    if calls[i] + previous_queries[i] >= self.max_queries:
                        break
                    proposal = adv_flat[i].copy()
                    proposal[j] = original_flat[i,j]
                    if ask(i, proposal):
                        adv_flat[i] = proposal
                        improved = True
                different = np.flatnonzero(adv_flat[i].view('u8') != original_flat[i].view('u8'))
                rng.shuffle(different)
                for j in different:
                    if calls[i] + previous_queries[i] >= self.max_queries:
                        break
                    best = float(adv_flat[i,j])
                    closest = float(original_flat[i,j])
                    for _ in range(self.binary_steps):
                        if calls[i] + previous_queries[i] >= self.max_queries:
                            break
                        candidate = propose(i, adv_flat[i], int(j), (best + closest) / 2.)
                        if candidate is None:
                            break  # precision limit or physical lattice
                        if ask(i, candidate):
                            adv_flat[i] = candidate
                            best = float(candidate[j])
                            improved = True
                        else:
                            closest = float(candidate[j])
                if not improved:
                    break
            if seeded:
                # Select only a surrogate-confirmed physical candidate.
                # Native mode additionally requires its original L-infinity cap.
                # No valid candidate means a recorded clean fallback.
                feasible = best_feasible[i]
                if feasible is None:
                    adv_flat[i] = original_flat[i]
                    success[i] = False
                else:
                    adv_flat[i] = feasible
                    seeded_final_feasible[i] = True
        return AttackResult(
            adversarial=adv,
            success_mask=success,
            queries=calls,
            intrinsic_feasible_mask=np.ones(n, dtype=bool),
            metadata={
                'method': ('saved_' + str(provider) + '_plus_pointwise' if seeded else 'constrained_random_init_plus_pointwise'),
                'initialization_cap': (1 if seeded else int(self.init_queries)),
                'seed_budget_policy': (
                    'saved_seed_unbounded_minimization_no_hard_norm'
                    if seeded and self.budget_mode == 'unbounded' else
                    'starting_seed_unbounded_final_native_linf'
                    if seeded else 'unchanged_native_random_initialization'),
                'starting_point_mode': ('saved_physical_seed' if seeded else 'constrained_random'),
                'seed_provider': provider,
                'seed_generation_inference_records': int(previous_queries.sum()),
                'seed_verification_inference_records': int(seed_verification_queries.sum()),
                'composite_surrogate_inference_records': int(previous_queries.sum() + calls.sum()),
                'initialization_distribution': ('uniform_physical_and_native_epsilon_intersection'
                    if self.budget_mode == 'native' else 'uniform_packet_source_relative_then_round'
                    if relative_flat is not None else 'uniform_declared_legal_physical_support_then_round'),
                'packet_relative_init_fraction': (None if relative_fraction is None else float(relative_fraction)),
                'relative_bound_semantics': ('abs(value - clean) <= fraction * abs(clean); zero-valued source frozen'
                    if relative_flat is not None else None),
                'total_query_budget': int(self.max_queries),
                'targeted': True,
                'target_label': int(self.target_label),
                'pointwise_refinement_attempted': bool(np.any(attempted)),
                'initialization_success_count': int(np.count_nonzero(attempted)),
                'clean_surrogate_benign_count': int(np.count_nonzero(clean_surrogate_benign)),
                'initialization_nonzero_draw_count': int(initializer_nonzero_draws.sum()),
                'initialization_surrogate_query_count': int(initializer_surrogate_queries.sum()),
                'initialization_failed_count': int(np.count_nonzero(
                    (labels != self.target_label) & ~attempted & ~clean_surrogate_benign)),
                # Policy labels are metadata, not additive integer diagnostics.
                'saved_seed_final_policy': ('no_hard_norm_independent_physical_gate'
                    if seeded and self.budget_mode == 'unbounded'
                    else 'native_linf' if seeded else 'not_seeded'),
                # Additive per-batch counters for the evaluator's generic
                # method-diagnostic aggregation. These distinguish a valid
                # unchanged result from failure of the initializer/refinement.
                'method_diagnostics': {
                    'source_count': int(n),
                    'saved_seed_admitted_count': int(seed_admitted.sum()),
                    'saved_seed_physically_changed_count': int(seeded_changed.sum()),
                    'saved_seed_pointwise_budget_compatible_count': int(seeded_budget_compatible.sum()),
                    'saved_seed_outside_budget_count': int(seeded_outside_budget.sum()),
                    'saved_seed_final_feasible_count': int(seeded_final_feasible.sum()),
                    'saved_seed_surrogate_benign_but_no_feasible_final_count': int(np.count_nonzero(
                        seeded_surrogate_benign & ~seeded_final_feasible)),
                    'saved_seed_surrogate_benign_count': int(seeded_surrogate_benign.sum()),
                    'saved_seed_query_cap_exhausted_count': int(seeded_over_query_cap.sum()),
                    'saved_seed_generation_query_count': int(previous_queries.sum()),
                    'saved_seed_verification_query_count': int(seed_verification_queries.sum()),
                    'clean_surrogate_benign_count': int(clean_surrogate_benign.sum()),
                    'initialization_nonzero_draw_count': int(initializer_nonzero_draws.sum()),
                    'initialization_surrogate_query_count': int(initializer_surrogate_queries.sum()),
                    'initialization_success_count': int(attempted.sum()),
                    'initialization_failed_count': int(np.count_nonzero(
                        (labels != self.target_label) & ~attempted & ~clean_surrogate_benign)),
                    'refinement_entered_count': int(attempted.sum()),
                    'raw_final_changed_count': int(np.count_nonzero(np.any(
                        adv_flat.view(np.uint64) != original_flat.view(np.uint64), axis=1))),
                    'relative_bound_raw_violation_count': int(np.count_nonzero(np.any(
                        np.abs(adv_flat - original_flat) > relative_flat, axis=1)))
                        if relative_flat is not None else 0,
                },
                'source_oracle': 'independently_pretrained_surrogate',
                'physical_proposal_topology': 'flat' if source.ndim == 2 else 'sequence',
            },
        )
