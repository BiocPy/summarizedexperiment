import copy

import delayedarray
import genomicranges
import numpy as np
import scipy.sparse as sp
from biocframe import BiocFrame
from iranges import IRanges

from summarizedexperiment import RangedSummarizedExperiment, SummarizedExperiment

__author__ = "jkanche"
__copyright__ = "jkanche"
__license__ = "MIT"


def _make_se():
    return SummarizedExperiment(
        assays={"counts": np.array([[1, 2, 3], [4, 5, 6]])},
        row_data=BiocFrame({"symbol": ["G1", "G2"]}),
        column_data=BiocFrame({"group": ["A", "B", "A"]}),
        row_names=["g1", "g2"],
        column_names=["s1", "s2", "s3"],
        metadata={"project": "test"},
    )


def _make_rse():
    gr = genomicranges.GenomicRanges(
        seqnames=["chr1", "chr2"],
        ranges=IRanges([1, 100], [10, 50]),
        strand=["+", "-"],
        mcols=BiocFrame({"score": [10, 20]}),
    )
    return RangedSummarizedExperiment(
        assays={"counts": np.array([[1, 2, 3], [4, 5, 6]])},
        row_ranges=gr,
        row_data=BiocFrame({"symbol": ["G1", "G2"]}),
        column_data=BiocFrame({"group": ["A", "B", "A"]}),
        row_names=["g1", "g2"],
        column_names=["s1", "s2", "s3"],
        metadata={"project": "test"},
    )


def test_se_eq_identical_and_copy():
    se1 = _make_se()
    se2 = _make_se()
    assert se1 == se2
    assert se1 == copy.deepcopy(se1)
    assert not (se1 != se2)


def test_se_eq_differences():
    base = _make_se()

    # different type
    assert base != "not an SE"
    assert base is not None

    # different assay values
    diff_assay = _make_se()
    diff_assay._assays["counts"][0, 0] = 99
    assert base != diff_assay

    # different assay keys
    diff_keys = SummarizedExperiment(
        assays={"norm": np.array([[1, 2, 3], [4, 5, 6]])},
        row_data=base.row_data,
        column_data=base.column_data,
        row_names=base.row_names,
        column_names=base.column_names,
        metadata=base.metadata,
    )
    assert base != diff_keys

    # different row_names / column_names
    assert base != base.set_row_names(["a", "b"])
    assert base != base.set_column_names(["x", "y", "z"])

    # different row_data / column_data / metadata
    assert base != base.set_row_data(BiocFrame({"symbol": ["G1", "G3"]}))
    assert base != base.set_column_data(BiocFrame({"group": ["A", "B", "B"]}))
    assert base != base.set_metadata({"project": "other"})

    # different shape
    smaller = SummarizedExperiment(assays={"counts": np.array([[1, 2]])})
    assert base != smaller


def test_se_eq_sparse_and_delayed():
    mat = np.array([[1, 0], [0, 2]])
    se_sparse1 = SummarizedExperiment(assays={"counts": sp.csr_matrix(mat)})
    se_sparse2 = SummarizedExperiment(assays={"counts": sp.csr_matrix(mat)})
    se_sparse_diff = SummarizedExperiment(assays={"counts": sp.csr_matrix(np.array([[1, 0], [0, 3]]))})
    assert se_sparse1 == se_sparse2
    assert se_sparse1 != se_sparse_diff

    se_da1 = SummarizedExperiment(assays={"counts": delayedarray.wrap(mat)})
    se_da2 = SummarizedExperiment(assays={"counts": delayedarray.wrap(mat)})
    assert se_da1 == se_da2
    assert se_da1 == SummarizedExperiment(assays={"counts": mat})


def test_se_vs_rse_symmetry():
    se = _make_se()
    rse = _make_rse()
    assert se != rse
    assert rse != se


def test_rse_eq():
    rse1 = _make_rse()
    rse2 = _make_rse()
    assert rse1 == rse2
    assert rse1 == copy.deepcopy(rse1)

    # different row_ranges coordinates
    gr_diff = genomicranges.GenomicRanges(
        seqnames=["chr1", "chr2"],
        ranges=IRanges([1, 200], [10, 50]),
        strand=["+", "-"],
        mcols=BiocFrame({"score": [10, 20]}),
    )
    assert rse1 != rse1.set_row_ranges(gr_diff)

    # different row_ranges mcols
    gr_mcols_diff = genomicranges.GenomicRanges(
        seqnames=["chr1", "chr2"],
        ranges=IRanges([1, 100], [10, 50]),
        strand=["+", "-"],
        mcols=BiocFrame({"score": [10, 99]}),
    )
    assert rse1 != rse1.set_row_ranges(gr_mcols_diff)

    # empty RSE
    assert RangedSummarizedExperiment() == RangedSummarizedExperiment()


def test_rse_eq_grl():
    gr1 = genomicranges.GenomicRanges(seqnames=["chr1"], ranges=IRanges([1], [10]), strand=["+"])
    gr2 = genomicranges.GenomicRanges(seqnames=["chr2"], ranges=IRanges([5], [15]), strand=["-"])
    grl1 = genomicranges.CompressedGenomicRangesList.from_list([gr1, gr2], names=["a", "b"])
    grl2 = genomicranges.CompressedGenomicRangesList.from_list([gr1, gr2], names=["a", "b"])
    grl_diff = genomicranges.CompressedGenomicRangesList.from_list([gr2, gr1], names=["a", "b"])

    rse1 = RangedSummarizedExperiment(assays={"counts": np.ones((2, 2))}, row_ranges=grl1)
    rse2 = RangedSummarizedExperiment(assays={"counts": np.ones((2, 2))}, row_ranges=grl2)
    rse_diff = RangedSummarizedExperiment(assays={"counts": np.ones((2, 2))}, row_ranges=grl_diff)

    assert rse1 == rse2
    assert rse1 != rse_diff
