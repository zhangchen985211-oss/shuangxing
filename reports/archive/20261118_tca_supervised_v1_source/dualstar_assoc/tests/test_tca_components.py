from __future__ import annotations

from fractions import Fraction
import itertools
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import essential_from_pose, rotation_from_quaternion, unit_vector
from dualstar.schema import TrackletBatch
from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.search.assignment import competition_assignment, integer_assignment, lower_cost_float, quantize_lower_costs
from dualstar.search.b0 import b0_cost_lower
from dualstar.search.pose_charts import PoseCell, cell_eta, center_essential, decode_pose, encode_pose, root_cells, split_cell


def _batch(seed=901, *, k=2, n=5, view="mixed"):
    rng = np.random.default_rng(seed)
    rotations = Rotation.random(k, random_state=rng).as_matrix()
    translations = unit_vector(rng.normal(size=(k, 3)))
    points = rng.normal(size=(k, n, 3))
    points[..., 2] += np.linspace(2., 8., n)
    a = unit_vector(points)
    b = np.stack([unit_vector(points[e] @ rotations[e].T + translations[e]) for e in range(k)])
    if view == "mixed":
        qa = Rotation.from_rotvec([0., np.pi/2, 0.]).as_matrix()
        qb = Rotation.from_rotvec([np.pi, 0., 0.]).as_matrix()
        a, b = a @ qa.T, b @ qb.T
    ids_a = np.arange(n, dtype=np.int64)*7+3
    ids_b = np.arange(n, dtype=np.int64)*11+1001
    times = np.broadcast_to(np.arange(k,dtype=float)[:,None],(k,n)).copy()
    return TrackletBatch("b0-test",np.arange(k),times,times.copy(),ids_a,ids_b,a,b,
                         np.ones((k,n),bool),np.ones((k,n),bool),
                         np.full((k,n),1e-3),np.full((k,n),1e-3),"test-input-hash")


def _direct_edge_cost(batch, k, i, j, rotation, translation, v_floor):
    E = essential_from_pose(rotation, translation)
    a, b = batch.bearing_a[k, i], batch.bearing_b[k, j]
    ea, etb = E @ a, E.T @ b
    residual = float(b @ ea)
    ga = etb - a * float(a @ etb)
    gb = ea - b * float(b @ ea)
    variance = batch.sigma_a_rad[k,i]**2 * float(ga@ga) + batch.sigma_b_rad[k,j]**2 * float(gb@gb)
    return residual*residual/max(variance,v_floor)


@pytest.mark.parametrize("seed", range(20))
def test_24_charts_encode_decode_random_rotations_and_translations(seed):
    rng=np.random.default_rng(seed)
    rotation=Rotation.random(random_state=rng).as_matrix()
    translation=unit_vector(rng.normal(size=3))
    rc,axis,sign,coordinates=encode_pose(rotation,translation)
    cell=next(c for c in root_cells() if (c.rotation_chart,c.translation_axis,c.translation_sign)==(rc,axis,sign))
    decoded_r,decoded_t=decode_pose(cell,coordinates)
    assert min(np.linalg.norm(decoded_r-rotation),np.linalg.norm(decoded_r+rotation))<1e-10
    np.testing.assert_allclose(decoded_t,translation,atol=1e-12)
    assert np.all(np.abs(coordinates)<=1.)


def test_root_chart_count_boundaries_and_closed_split_cover():
    roots=root_cells()
    assert len(roots)==24
    assert len({(c.rotation_chart,c.translation_axis,c.translation_sign) for c in roots})==24
    for cell in roots:
        children=split_cell(cell)
        assert children is not None
        left,right=children
        assert left.parent_id==right.parent_id==cell.cell_id
        assert left.depth==right.depth==cell.depth+1
        dimension=int(np.argmax(cell.widths))
        midpoint=cell.lower[dimension]+cell.widths[dimension]*0.5
        assert left.upper[dimension]==right.lower[dimension]==midpoint
        for other in set(range(5))-{dimension}:
            assert left.lower[other]==right.lower[other]==cell.lower[other]
            assert left.upper[other]==right.upper[other]==cell.upper[other]
        for _ in range(50):
            # For random parent points, exactly one child contains the point except the shared split face.
            rng=np.random.default_rng(_+cell.rotation_chart*100+cell.translation_axis*2+(cell.translation_sign>0))
            x=rng.uniform(cell.lower,cell.upper)
            covered=any(np.all(x>=c.lower)&np.all(x<=c.upper) for c in children)
            assert covered
    # An exact chart pole and both coordinate-axis signs remain representable.
    for axis in range(3):
        for sign in (-1,1):
            t=np.zeros(3);t[axis]=sign
            rc,ta,ts,x=encode_pose(np.eye(3),t)
            r2,t2=decode_pose(next(c for c in roots if (c.rotation_chart,c.translation_axis,c.translation_sign)==(rc,ta,ts)),x)
            np.testing.assert_allclose(t2,t,atol=1e-14)
            np.testing.assert_allclose(r2,np.eye(3),atol=1e-14)


@pytest.mark.parametrize("seed",range(12))
def test_b0_is_below_direct_cost_for_random_poses_inside_random_cells(seed):
    rng=np.random.default_rng(seed)
    batch=_batch(seed+500,k=3,n=5)
    root=root_cells()[seed%24]
    cell=root
    for _ in range(seed%4):
        children=split_cell(cell)
        assert children is not None
        cell=children[int(rng.integers(0,2))]
    result=b0_cost_lower(batch,cell,v_floor=1e-24)
    for _ in range(80):
        x=rng.uniform(cell.lower,cell.upper)
        R,t=decode_pose(cell,x)
        for k in range(batch.k):
            for i in range(batch.n_a):
                for j in range(batch.n_b):
                    actual=_direct_edge_cost(batch,k,i,j,R,t,1e-24)
                    assert result.observation_lower[k,i,j] <= actual + 2e-9*max(1.,actual)
        assert np.isclose(result.edge_lower.min(),result.observation_lower.sum(axis=0).min())
    assert result.precision_mode=="prototype_float64"
    assert result.interval_certified is False


def test_b0_rejects_malformed_input_floor_and_returns_all_edge_shapes():
    batch=_batch(k=2,n=5)
    result=b0_cost_lower(batch,root_cells()[0])
    assert result.edge_lower.shape==(5,5)
    assert result.observation_lower.shape==(2,5,5)
    assert result.variance_upper.shape==(2,5,5)
    with pytest.raises(ValueError):b0_cost_lower(batch,root_cells()[0],v_floor=0.)
    invalid=TrackletBatch(**{**batch.__dict__,"sigma_b_rad":np.full((2,5),2e-3)})
    with pytest.raises(ValueError):b0_cost_lower(invalid,root_cells()[0])


def _brute(costs, forbidden=()):
    n=len(costs);best=None;best_mapping=None
    forbidden=set(forbidden)
    for mapping in itertools.permutations(range(n)):
        vals=[costs[i][j] for i,j in enumerate(mapping)]
        if any(v is None or (i,j) in forbidden for i,(j,v) in enumerate(zip(mapping,vals))):
            continue
        total=sum(vals)
        if best is None or (total,mapping)<(best,best_mapping):best,best_mapping=total,mapping
    return best,best_mapping


@pytest.mark.parametrize("seed",range(20))
def test_integer_hungarian_matches_bruteforce_with_deleted_edges(seed):
    rng=np.random.default_rng(seed)
    for n in range(1,7):
        costs=[]
        for i in range(n):
            row=[]
            for j in range(n):row.append(None if rng.random()<.22 else int(rng.integers(0,100)))
            costs.append(row)
        expected,mapping=_brute(costs)
        result=integer_assignment(costs)
        assert result.feasible==(expected is not None)
        if expected is not None:
            assert result.integer_cost==expected and result.mapping==mapping
            assert result.dual_verified


@pytest.mark.parametrize("seed",range(12))
def test_competition_assignment_equals_best_mapping_other_than_incumbent(seed):
    rng=np.random.default_rng(seed+200)
    for n in range(2,7):
        costs=[[int(v) for v in rng.integers(0,20,size=n)] for _ in range(n)]
        incumbent=tuple(int(x) for x in rng.permutation(n))
        expected,mapping=_brute(costs)
        competing_cost,competing_mapping=min((sum(costs[i][j] for i,j in enumerate(p)),p)
            for p in itertools.permutations(range(n)) if p!=incumbent)
        result=competition_assignment(costs,incumbent)
        assert result.ordinary.integer_cost==expected
        assert result.competing.integer_cost==competing_cost
        assert result.competing.mapping==competing_mapping
        for i,alternative in enumerate(result.forbidden_edge_results):
            assert alternative.feasible and alternative.mapping[i]!=incumbent[i]


def test_integer_assignment_infeasible_and_duplicate_tie_results():
    assert not integer_assignment([[1,None],[1,None]]).feasible
    result=integer_assignment([[0,0],[0,0]])
    assert result.mapping==(0,1) and result.integer_cost==0 and result.dual_verified
    competition=competition_assignment([[0,0],[0,0]],(0,1))
    assert competition.competing.mapping==(1,0) and competition.competing.integer_cost==0


@pytest.mark.parametrize("value",[0.,1/3,2.**-100,1e100,1.23456789012345])
def test_exact_binary_down_quantization_never_exceeds_input(value):
    (integer,)=quantize_lower_costs([[value]],scale_bits=32)[0]
    assert Fraction(integer,2**32)<=Fraction.from_float(value)
    lowered=lower_cost_float(integer,scale_bits=32)
    assert Fraction.from_float(lowered)<=Fraction(integer,2**32)


@pytest.mark.parametrize("v_floor", [1e-24, 1e4])
def test_narrow_b0_boxes_have_nonzero_bounds_and_never_exceed_sampled_cost(v_floor):
    rng=np.random.default_rng(183)
    batch=_batch(k=3,n=5)
    nonzero=0
    for root in root_cells():
        center=rng.uniform(-.7,.7,5)
        halfwidth=2.**rng.uniform(-14.,-9.,5)
        cell=PoseCell(root.rotation_chart,root.translation_axis,root.translation_sign,center-halfwidth,center+halfwidth)
        result=b0_cost_lower(batch,cell,v_floor=v_floor)
        nonzero+=np.count_nonzero(result.edge_lower)
        center_E=center_essential(cell)
        for _ in range(16):
            R,t=decode_pose(cell,rng.uniform(cell.lower,cell.upper))
            E=essential_from_pose(R,t)
            assert np.linalg.norm(E-center_E,ord=2) <= result.eta+1e-14
            # Independent tangent projector calculation, without the B0 basis code.
            a,b=batch.bearing_a,batch.bearing_b
            ea,etb=a@E.T,b@E
            residual=np.einsum('kjc,kic->kij',b,ea)
            ga=etb[:,None,:,:]-residual[:,:,:,None]*a[:,:,None,:]
            gb=ea[:,:,None,:]-residual[:,:,:,None]*b[:,None,:,:]
            variance=batch.sigma_a_rad[:,:,None]**2*np.sum(ga*ga,axis=-1)
            variance+=batch.sigma_b_rad[:,None,:]**2*np.sum(gb*gb,axis=-1)
            cost=residual**2/np.maximum(variance,v_floor)
            assert np.all(result.observation_lower <= cost+1e-9*np.maximum(1,cost))
            assert np.all(result.edge_lower <= cost.sum(axis=0)+1e-8*np.maximum(1,cost.sum(axis=0)))
    assert nonzero > 24*20


def test_point_cell_b0_equals_objective_with_floor_and_zero_width_is_unsplittable():
    batch=_batch(k=1,n=5)
    for floor in [1e-24,1e4]:
        for root in root_cells():
            x=np.array([.3,-.2,.8,.1,-.7])
            cell=PoseCell(root.rotation_chart,root.translation_axis,root.translation_sign,x,x)
            assert split_cell(cell) is None and cell_eta(cell)==0.
            result=b0_cost_lower(batch,cell,v_floor=floor)
            R,t=decode_pose(cell,x)
            expected=np.array([[_direct_edge_cost(batch,0,i,j,R,t,floor) for j in range(5)] for i in range(5)])
            np.testing.assert_allclose(result.edge_lower,expected,rtol=2e-13,atol=1e-12)


def test_chart_boundaries_invalid_inputs_and_unmodifiable_cell_endpoints():
    for q in [[1,1,1,1],[0,1,0,0],[0,0,1,0],[0,0,0,1],[-1,1,-1,1]]:
        R=rotation_from_quaternion(q)
        for t in [[1,1,1],[-1,-1,-1],[-1,1,0]]:
            rc,axis,sign,x=encode_pose(R,t)
            root=next(c for c in root_cells() if (c.rotation_chart,c.translation_axis,c.translation_sign)==(rc,axis,sign))
            actual_R,actual_t=decode_pose(root,x)
            np.testing.assert_allclose(actual_R,R,atol=1e-14)
            np.testing.assert_allclose(actual_t,unit_vector(t),atol=1e-14)
    with pytest.raises(ValueError):PoseCell(4,0,1,-np.ones(5),np.ones(5))
    with pytest.raises(ValueError):PoseCell(0,0,1,-np.ones(5)*2,np.ones(5))
    with pytest.raises(ValueError):PoseCell(0,0,1,np.ones(5),-np.ones(5))
    with pytest.raises(ValueError):root_cells()[0].lower[0]=0.
    with pytest.raises(ValueError):decode_pose(root_cells()[0],[2.,0,0,0,0])


@pytest.mark.parametrize("n", range(1,9))
def test_integer_assignment_and_competition_match_independent_dp_n_up_to_eight(n):
    rng=np.random.default_rng(410+n)
    for _ in range(12):
        costs=[[None if rng.random()<.18 else int(rng.integers(-20,30))*(10**80)+int(rng.integers(0,3))
                for _ in range(n)] for _ in range(n)]
        incumbent=tuple(int(i) for i in rng.permutation(n))
        actual=competition_assignment(costs,incumbent)
        for result,expected in [(actual.ordinary,assignment_dp(costs)),
                                (actual.competing,assignment_dp(costs,exclude_mapping=incumbent))]:
            assert result.feasible==expected['feasible']
            assert result.integer_cost==expected['integer_cost']
            assert result.mapping==expected['mapping']
            if result.feasible:assert result.dual_verified


def test_down_quantization_and_infeasible_assignment_boundary_values():
    largest=np.finfo(float).max
    smallest=np.nextafter(0.,1.)
    quantized=quantize_lower_costs([[largest,smallest],[smallest,largest]])
    assert isinstance(quantized[0][0],int) and quantized[1][0]==0
    assert lower_cost_float(quantized[0][0])<=largest
    for value in [float('inf'),float('nan'),-1.]:
        with pytest.raises(ValueError):quantize_lower_costs([[value]])
    with pytest.raises(ValueError):integer_assignment([[.1]])
    with pytest.raises(ValueError):integer_assignment([[True]])
    with pytest.raises(ValueError):competition_assignment([[1,2],[2,1]],(0,0))
    singleton=competition_assignment([[3]],(0,))
    assert singleton.ordinary.feasible and not singleton.competing.feasible

