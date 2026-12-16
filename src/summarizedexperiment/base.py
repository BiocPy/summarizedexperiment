from __future__ import annotations

import warnings
from collections import OrderedDict, namedtuple
from collections.abc import Mapping, Sequence
from typing import Any
from warnings import warn

import biocframe
import biocutils as ut
import numpy as np

from ._frameutils import _sanitize_frame
from .type_checks import is_matrix_like

__author__ = "jkanche, keviny2"
__copyright__ = "jkanche"
__license__ = "MIT"

SliceResult = namedtuple(
    "SlicerResult",
    [
        "rows",
        "columns",
        "assays",
        "row_names",
        "column_names",
        "row_indices",
        "col_indices",
    ],
)


def _guess_assay_shape(assays, rows, cols, row_names, col_names) -> tuple:
    _keys = list(assays.keys())
    if len(_keys) > 0:
        _first = _keys[0]
        mat = assays[_first]
        if not hasattr(mat, "shape"):
            raise TypeError(f"Assay: '{_first}' is not a supported matrix representation.")
        return mat.shape

    _r = 0
    if rows is not None:
        _r = rows.shape[0]
    elif row_names is not None:
        _r = len(row_names)

    _c = 0
    if cols is not None:
        _c = cols.shape[0]
    elif col_names is not None:
        _c = len(col_names)

    return (_r, _c)


def _validate_assays(assays, shape) -> tuple:
    if assays is None or not isinstance(assays, dict):  # or len(assays.keys()) == 0
        raise Exception("`assays` must be a dictionary and contain atleast one 2-dimensional matrix.")

    for asy, mat in assays.items():
        if not is_matrix_like(mat):
            raise TypeError(f"Assay: '{asy}' is not a supported matrix representation.")

        if len(mat.shape) > 2:
            raise ValueError(
                f"Only 2-dimensional matrices are accepted, provided {len(mat.shape)} dimensions for `assay`: '{asy}'."
            )

        if shape is None:
            shape = mat.shape
            continue

        if mat.shape != shape:
            raise ValueError(f"Assay: '{asy}' must be of shape '{shape}' but provided '{mat.shape}'.")


def _validate_rows(rows, names, shape):
    if not isinstance(rows, biocframe.BiocFrame):
        raise TypeError("'row_data' is not a `BiocFrame` object.")

    if rows.shape[0] != shape[0]:
        raise ValueError(
            f"Number of features ('row_data') mismatch with number of rows in assays. Must be '{shape[0]}'"
            f" but provided '{rows.shape[0]}'."
        )

    if names is not None:
        if len(names) != shape[0]:
            raise ValueError(
                f"Length of 'row_names' mismatch with number of rows. Must be '{shape[0]}' but provided '{len(names)}'."
            )

        if len(set(names)) != len(names):
            warn("'row_data' does not contain unique 'row_names'.", UserWarning)


def _validate_cols(cols, names, shape):
    if not isinstance(cols, biocframe.BiocFrame):
        raise TypeError("'column_data' is not a `BiocFrame` object.")

    if cols.shape[0] != shape[1]:
        raise ValueError(
            f"Number of samples ('column_data') mismatch with number of columns in assays. Must be '{shape[1]}'"
            f" but provided '{cols.shape[0]}'."
        )

    if names is not None:
        if len(names) != shape[1]:
            raise ValueError(
                f"Length of 'column_names' mismatch with number of columns. Must be '{shape[1]}'"
                f" but provided '{len(names)}'."
            )

        if len(set(names)) != len(names):
            warn("'column_data' does not contain unique 'row_names'.", UserWarning)


def _sanitize_metadata_for_anndata(value: Any) -> Any:
    """Recursively convert ``NamedList`` containers into plain ``dict``s for ``AnnData.uns``."""
    if isinstance(value, ut.NamedList):
        if len(value) == 0:
            return {}

        names = value.names
        if names is None:
            warn(
                "Unnamed 'NamedList' in metadata; assigning positional names for AnnData export.",
                UserWarning,
            )
            return {f"item{i + 1}": _sanitize_metadata_for_anndata(item) for i, item in enumerate(value)}

        result = {}
        has_empty = False
        has_dup = False
        for i, (name, item) in enumerate(zip(names, value)):
            if name is None or name == "":
                has_empty = True
                candidate = f"item{i + 1}"
            else:
                candidate = str(name)

            key = candidate
            if key in result:
                if candidate == str(name):
                    has_dup = True
                suffix = 1
                while f"{candidate}.{suffix}" in result:
                    suffix += 1
                key = f"{candidate}.{suffix}"

            result[key] = _sanitize_metadata_for_anndata(item)

        if has_empty:
            warn(
                "Empty name(s) in 'NamedList' metadata; assigning positional names for AnnData export.",
                UserWarning,
            )
        if has_dup:
            warn(
                "Duplicate name(s) in 'NamedList' metadata; disambiguating for AnnData export.",
                UserWarning,
            )
        return result

    if isinstance(value, Mapping):
        return {str(k): _sanitize_metadata_for_anndata(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_sanitize_metadata_for_anndata(v) for v in value]

    if isinstance(value, tuple):
        return list(_sanitize_metadata_for_anndata(v) for v in value)

    return value


def _matrices_equal(m1: Any, m2: Any) -> bool:
    """Compare two assay matrix-like objects for elementwise equality."""
    if m1 is m2:
        return True

    if getattr(m1, "shape", None) != getattr(m2, "shape", None):
        return False

    try:
        from delayedarray import (
            DelayedArray,
            is_sparse,
            to_dense_array,
            to_scipy_sparse_matrix,
        )

        if isinstance(m1, DelayedArray) or isinstance(m2, DelayedArray):
            if is_sparse(m1) and is_sparse(m2):
                m1 = to_scipy_sparse_matrix(m1)
                m2 = to_scipy_sparse_matrix(m2)
            else:
                return np.array_equal(to_dense_array(m1), to_dense_array(m2))
    except ImportError:
        pass

    try:
        from scipy import sparse

        s1 = sparse.issparse(m1)
        s2 = sparse.issparse(m2)
        if s1 or s2:
            if s1 and s2:
                return (m1 != m2).nnz == 0
            a1 = m1.toarray() if s1 else np.asarray(m1)
            a2 = m2.toarray() if s2 else np.asarray(m2)
            return np.array_equal(a1, a2)
    except ImportError:
        pass

    if isinstance(m1, np.ndarray) or isinstance(m2, np.ndarray):
        return np.array_equal(m1, m2)

    try:
        return bool(m1 == m2)
    except Exception:
        return np.array_equal(m1, m2)


class BaseSE(ut.BiocObject):
    """Base class for ``SummarizedExperiment``. This class provides common properties and methods that can be utilized
    across all derived classes.

    This container represents genomic experiment data in the form of
    ``assays``, features in ``row_data``, sample data in ``column_data``,
    and any other relevant ``metadata``.

    If row_names are not provided, the row_names from row_data are used as
    the experiment's row names. Similarly if column_names are not provided
    the row_names of the column_data are used as the experiment's column
    names.
    """

    def __init__(
        self,
        assays: dict[str, Any] = None,
        row_data: biocframe.BiocFrame | None = None,
        column_data: biocframe.BiocFrame | None = None,
        row_names: list[str] | None = None,
        column_names: list[str] | None = None,
        metadata: dict[str, Any] | ut.NamedList | None = None,
        _validate: bool = True,
    ) -> None:
        """Initialize an instance of ``BaseSE``.

        Args:
            assays:
                A dictionary containing matrices, with assay names as keys
                and 2-dimensional matrices represented as either
                :py:class:`~numpy.ndarray` or :py:class:`~scipy.sparse.spmatrix`.

                Alternatively, you may use any 2-dimensional matrix that has
                the ``shape`` property and implements the slice operation
                using the ``__getitem__`` dunder method.

                All matrices in assays must be 2-dimensional and have the
                same shape (number of rows, number of columns).

            row_data:
                Features, must be the same length as the number of rows of
                the matrices in assays.

                Feature information is coerced to a
                :py:class:`~biocframe.BiocFrame.BiocFrame`. Defaults to None.

            column_data:
                Sample data, must be the same length as the number of
                columns of the matrices in assays.

                Sample information is coerced to a
                :py:class:`~biocframe.BiocFrame.BiocFrame`. Defaults to None.

            row_names:
                A list of strings, same as the number of rows.

                If ``row_names`` are not provided, these are inferred from
                ``row_data``.

                Defaults to None.

            column_names:
                A list of string, same as the number of columns.

                if ``column_names`` are not provided, these are inferred from
                ``column_data``.

                Defaults to None.

            metadata:
                Additional experimental metadata describing the methods.
                Defaults to None.

            _validate:
                Internal use only.
        """
        super().__init__(metadata=metadata, _validate=_validate)

        self._assays = assays if assays is not None else {}

        self._shape = _guess_assay_shape(self._assays, row_data, column_data, row_names, column_names)

        if self._shape is None:
            raise RuntimeError("Failed to guess the 'shape' from the provided parameters!")

        self._rows = _sanitize_frame(row_data, self._shape[0])
        self._cols = _sanitize_frame(column_data, self._shape[1])

        if row_names is None:
            row_names = self._rows.row_names if hasattr(self._rows, "row_names") else None

        if row_names is not None and not isinstance(row_names, ut.Names):
            row_names = ut.Names(row_names)
        self._row_names = row_names

        if column_names is None:
            column_names = self._cols.row_names if hasattr(self._cols, "row_names") else None

        if column_names is not None and not isinstance(column_names, ut.Names):
            column_names = ut.Names(column_names)
        self._column_names = column_names

        if _validate:
            _validate_assays(self._assays, self._shape)

            if self._shape is None:
                raise RuntimeError("Cannot guess 'shape' from assays!")

            _validate_rows(self._rows, self._row_names, self._shape)
            _validate_cols(self._cols, self._column_names, self._shape)

    #########################
    ######>> Copying <<######
    #########################

    def __deepcopy__(self, memo=None, _nil=[]):
        """
        Returns:
            A deep copy of the current ``BaseSE``.
        """
        from copy import deepcopy

        _assays_copy = deepcopy(self._assays)
        _rows_copy = deepcopy(self._rows)
        _cols_copy = deepcopy(self._cols)
        _metadata_copy = deepcopy(self.metadata)
        _row_names_copy = deepcopy(self._row_names)
        _col_names_copy = deepcopy(self._column_names)

        current_class_const = type(self)
        return current_class_const(
            assays=_assays_copy,
            row_data=_rows_copy,
            column_data=_cols_copy,
            row_names=_row_names_copy,
            column_names=_col_names_copy,
            metadata=_metadata_copy,
            _validate=False,
        )

    def __copy__(self):
        """
        Returns:
            A shallow copy of the current ``BaseSE``.
        """
        current_class_const = type(self)
        return current_class_const(
            assays=self._assays,
            row_data=self._rows,
            column_data=self._cols,
            row_names=self._row_names,
            column_names=self._column_names,
            metadata=self._metadata,
            _validate=False,
        )

    def copy(self):
        """Alias for :py:meth:`~__copy__`."""
        return self.__copy__()

    ######################################
    ######>> length and iterators <<######
    ######################################

    def __len__(self) -> int:
        """
        Returns:
            Number of rows.
        """
        return self.shape[0]

    @property
    def shape(self) -> tuple[int, int]:
        """Get shape of the experiment.

        Returns:
            Tuple[int, int]: A tuple (m,n),
            where `m` is the number of features/rows, and
            `n` is the number of samples/columns.
        """
        return self._shape

    @property
    def dims(self) -> tuple[int, int]:
        """Alias to :py:attr:`~summarizedexperiment.BaseSE.BaseSE.shape`.

        Returns:
            Tuple[int, int]: A tuple (m,n),
            where `m` is the number of features/rows, and
            `n` is the number of samples/columns.
        """
        return self.shape

    ##########################
    ######>> Printing <<######
    ##########################

    def __repr__(self) -> str:
        """
        Returns:
            A string representation.
        """
        output = f"{type(self).__name__}(number_of_rows={self.shape[0]}"
        output += f", number_of_columns={self.shape[1]}"
        output += ", assays=" + ut.print_truncated_list(self.assay_names)
        output += ", row_data=" + self._rows.__repr__()
        output += ", column_data=" + self._cols.__repr__()

        if self._row_names is not None:
            output += ", row_names=" + ut.print_truncated_list(self._row_names)

        if self._column_names is not None:
            output += ", column_names=" + ut.print_truncated_list(self._column_names)

        if len(self._metadata) > 0:
            output += ", metadata=" + ut.print_truncated_dict(self._metadata)

        output += ")"
        return output

    def __str__(self) -> str:
        """
        Returns:
            A pretty-printed string containing the contents of this object.
        """
        output = f"class: {type(self).__name__}\n"

        output += f"dimensions: ({self.shape[0]}, {self.shape[1]})\n"

        output += f"assays({len(self.assay_names)}): {ut.print_truncated_list(self.assay_names)}\n"

        output += (
            f"row_data columns({len(self._rows.column_names)}): {ut.print_truncated_list(self._rows.column_names)}\n"
        )
        output += f"row_names({0 if self._row_names is None else len(self._row_names)}): {' ' if self._row_names is None else ut.print_truncated_list(self._row_names)}\n"

        output += (
            f"column_data columns({len(self._cols.column_names)}): {ut.print_truncated_list(self._cols.column_names)}\n"
        )
        output += f"column_names({0 if self._column_names is None else len(self._column_names)}): {' ' if self._column_names is None else ut.print_truncated_list(self._column_names)}\n"

        output += f"metadata({len(self.metadata)!s}): {ut.print_truncated_list(list(self.metadata.keys()), sep=' ', include_brackets=False, transform=lambda y: y)}"

        return output

    def __eq__(self, other: object) -> bool:
        """Check if the current object is equal to another.

        Args:
            other:
                Object to compare with.

        Returns:
            True if the objects are equal, False otherwise.
        """
        if type(self) is not type(other):
            return False

        if self._shape != other._shape:
            return False

        if self._row_names != other._row_names:
            return False

        if self._column_names != other._column_names:
            return False

        if self._rows != other._rows:
            return False

        if self._cols != other._cols:
            return False

        if self._metadata != other._metadata:
            return False

        if self._assays.keys() != other._assays.keys():
            return False

        for k in self._assays:
            if not _matrices_equal(self._assays[k], other._assays[k]):
                return False

        return True

    ########################
    ######>> assays <<######
    ########################

    def get_assays(self) -> dict[str, Any]:
        """Access assays/experimental data.

        Returns:
            A dictionary with keys as assay names and value
            the experimental data.
        """
        return self._assays

    def set_assays(self, assays: dict[str, Any], in_place: bool = False) -> BaseSE:
        """Set new experiment data (assays).

        Args:
            assays:
                New assays.

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """

        _validate_assays(assays, self._shape)
        output = self._define_output(in_place)
        output._assays = assays
        return output

    @property
    def assays(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_assays`."""
        return self.get_assays()

    @assays.setter
    def assays(self, assays: dict[str, Any]):
        """Alias for :py:meth:`~set_assays` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'assays' is an in-place operation, use 'set_assays' instead",
            UserWarning,
        )
        self.set_assays(assays, in_place=True)

    ##########################
    ######>> row_data <<######
    ##########################

    def get_row_data(self, replace_row_names: bool = True) -> biocframe.BiocFrame:
        """Get features, the `row_names` of row_data are replaced by the row_names from the experiment.

        Args:
            replace_row_names:
                Whether to replace `row_data`'s row_names with the row_names
                from the experiment.

                Defaults to True.

        Returns:
            Feature information.
        """
        _row_copy = self._rows.copy()

        if replace_row_names:
            return _row_copy.set_row_names(self._row_names, in_place=False)

        return _row_copy

    def set_row_data(
        self,
        rows: biocframe.BiocFrame | None,
        replace_row_names: bool = False,
        in_place: bool = False,
    ) -> BaseSE:
        """Set new feature information.

        Args:
            rows:
                New feature information.

                If ``rows`` is None, an empty
                :py:class:`~biocframe.BiocFrame.BiocFrame`
                object is created.

            replace_row_names:
                Whether to replace experiment's row_names with the names from the
                new object. Defaults to False.

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        rows = _sanitize_frame(rows, self._shape[0])
        _validate_rows(rows, self._row_names, self._shape)

        output = self._define_output(in_place)
        output._rows = rows

        if replace_row_names:
            return output.set_row_names(rows._row_names, in_place=in_place)

        return output

    @property
    def rowdata(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_rowdata`."""
        return self.get_row_data()

    @rowdata.setter
    def rowdata(self, rows: biocframe.BiocFrame | None):
        """Alias for :py:meth:`~set_rowdata` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'rowdata' is an in-place operation, use 'set_rowdata' instead",
            UserWarning,
        )
        self.set_row_data(rows, in_place=True)

    @property
    def row_data(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_rowdata`."""
        return self.get_row_data()

    @row_data.setter
    def row_data(self, rows: biocframe.BiocFrame | None):
        """Alias for :py:meth:`~set_rowdata` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'rowdata' is an in-place operation, use 'set_rowdata' instead",
            UserWarning,
        )
        self.set_row_data(rows, in_place=True)

    ##########################
    ######>> col_data <<######
    ##########################

    def get_column_data(self, replace_row_names: bool = True) -> biocframe.BiocFrame:
        """Get sample data.

        Args:
            replace_row_names:
                Whether to replace `column_data`'s row_names with the
                row_names from the experiment.

                Defaults to True.

        Returns:
            Sample information.
        """
        _col_copy = self._cols.copy()

        if replace_row_names:
            return _col_copy.set_row_names(self._column_names, in_place=False)

        return _col_copy

    def set_column_data(
        self,
        cols: biocframe.BiocFrame | None,
        replace_column_names: bool = False,
        in_place: bool = False,
    ) -> BaseSE:
        """Set sample data.

        Args:
            cols:
                New sample data.

                If ``cols`` is None, an empty
                :py:class:`~biocframe.BiocFrame.BiocFrame`
                object is created.

            replace_column_names:
                Whether to replace experiment's column_names with the names from the
                new object. Defaults to False.

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        cols = _sanitize_frame(cols, self._shape[1])
        _validate_cols(cols, self._column_names, self._shape)

        output = self._define_output(in_place)
        output._cols = cols

        if replace_column_names:
            return output.set_column_names(cols.row_names, in_place=in_place)

        return output

    @property
    def columndata(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_coldata`."""
        return self.get_column_data()

    @columndata.setter
    def columndata(self, cols: biocframe.BiocFrame | None):
        """Alias for :py:meth:`~set_coldata` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'coldata' is an in-place operation, use 'set_columndata' instead",
            UserWarning,
        )
        self.set_column_data(cols, in_place=True)

    @property
    def coldata(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_coldata`."""
        return self.get_column_data()

    @coldata.setter
    def coldata(self, cols: biocframe.BiocFrame | None):
        """Alias for :py:meth:`~set_coldata` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'coldata' is an in-place operation, use 'set_columndata' instead",
            UserWarning,
        )
        self.set_column_data(cols, in_place=True)

    @property
    def column_data(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_coldata`."""
        return self.get_column_data()

    @column_data.setter
    def column_data(self, cols: biocframe.BiocFrame | None):
        """Alias for :py:meth:`~set_coldata` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'coldata' is an in-place operation, use 'set_coldata' instead",
            UserWarning,
        )
        self.set_column_data(cols, in_place=True)

    @property
    def col_data(self) -> dict[str, Any]:
        """Alias for :py:meth:`~get_coldata`."""
        return self.get_column_data()

    @col_data.setter
    def col_data(self, cols: biocframe.BiocFrame | None):
        """Alias for :py:meth:`~set_coldata` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'coldata' is an in-place operation, use 'set_columndata' instead",
            UserWarning,
        )
        self.set_column_data(cols, in_place=True)

    ##########################
    ######>> row names <<#####
    ##########################

    def get_row_names(self) -> ut.Names | None:
        """
        Returns:
            List of row names, or None if no row names are available.
        """
        return self._row_names

    def set_row_names(self, names: list[str] | None, in_place: bool = False) -> BaseSE:
        """Set new row names.

        Args:
            names:
                New names, same as the number of rows.

                May be `None` to remove row names.

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        if names is not None and not isinstance(names, ut.Names):
            names = ut.Names(names)

        _validate_rows(self._rows, names, self.shape)

        output = self._define_output(in_place)
        output._row_names = names
        return output

    @property
    def rownames(self) -> ut.Names | None:
        """Alias for :py:attr:`~get_row_names`, provided for back-compatibility."""
        return self.get_row_names()

    @rownames.setter
    def rownames(self, names: list[str] | None):
        """Alias for :py:meth:`~set_row_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'row_names' is an in-place operation, use 'set_row_names' instead",
            UserWarning,
        )
        self.set_row_names(names, in_place=True)

    @property
    def row_names(self) -> ut.Names | None:
        """Alias for :py:attr:`~get_row_names`, provided for back-compatibility."""
        return self.get_row_names()

    @row_names.setter
    def row_names(self, names: list[str] | None):
        """Alias for :py:meth:`~set_row_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'row_names' is an in-place operation, use 'set_row_names' instead",
            UserWarning,
        )
        self.set_row_names(names, in_place=True)

    #############################
    ######>> column names <<#####
    #############################

    def get_column_names(self) -> ut.Names | None:
        """
        Returns:
            List of column names, or None if no column names are available.
        """
        return self._column_names

    def set_column_names(self, names: list[str] | None, in_place: bool = False) -> BaseSE:
        """Set new column names.

        Args:
            names:
                New names, same as the number of columns.

                May be `None` to remove column names.

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        if names is not None and not isinstance(names, ut.Names):
            names = ut.Names(names)

        _validate_cols(self._cols, names, self.shape)

        output = self._define_output(in_place)
        output._column_names = names
        return output

    @property
    def columnnames(self) -> ut.Names | None:
        """Alias for :py:attr:`~get_column_names`, provided for back-compatibility."""
        return self.get_column_names()

    @columnnames.setter
    def columnnames(self, names: list[str] | None):
        """Alias for :py:meth:`~set_column_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'column_names' is an in-place operation, use 'set_column_names' instead",
            UserWarning,
        )
        self.set_column_names(names, in_place=True)

    @property
    def colnames(self) -> ut.Names | None:
        """Alias for :py:attr:`~get_column_names`, provided for back-compatibility."""
        return self.get_column_names()

    @colnames.setter
    def colnames(self, names: list[str] | None):
        """Alias for :py:meth:`~set_column_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'column_names' is an in-place operation, use 'set_column_names' instead",
            UserWarning,
        )
        self.set_column_names(names, in_place=True)

    @property
    def col_names(self) -> ut.Names | None:
        """Alias for :py:attr:`~get_column_names`, provided for back-compatibility."""
        return self.get_column_names()

    @col_names.setter
    def col_names(self, names: list[str] | None):
        """Alias for :py:meth:`~set_column_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'column_names' is an in-place operation, use 'set_column_names' instead",
            UserWarning,
        )
        self.set_column_names(names, in_place=True)

    @property
    def column_names(self) -> ut.Names | None:
        """Alias for :py:attr:`~get_column_names`, provided for back-compatibility."""
        return self.get_column_names()

    @column_names.setter
    def column_names(self, names: list[str] | None):
        """Alias for :py:meth:`~set_column_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'column_names' is an in-place operation, use 'set_column_names' instead",
            UserWarning,
        )
        self.set_column_names(names, in_place=True)

    #############################
    ######>> assay names <<######
    #############################

    def get_assay_names(self) -> list[str]:
        """Get assay names.

        Returns:
            List of assay names.
        """
        return list(self.assays.keys())

    def set_assay_names(self, names: list[str], in_place: bool = False) -> BaseSE:
        """Replace :py:attr:`~summarizedexperiment.BaseSE.BaseSE.assays`'s names.

        Args:
            names:
                New names.

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        current_names = self.assay_names
        if len(names) != len(current_names):
            raise ValueError("Length of 'names' does not match the number of `assays`.")

        new_assays = OrderedDict()
        for idx in range(len(names)):
            new_assays[names[idx]] = self._assays.pop(current_names[idx])

        output = self._define_output(in_place)
        output._assays = new_assays
        return output

    @property
    def assay_names(self) -> list[str]:
        """Alias for :py:attr:`~get_assay_names`."""
        return self.get_assay_names()

    @assay_names.setter
    def assay_names(self, names: list[str]):
        """Alias for :py:attr:`~set_assay_names` with ``in_place = True``.

        As this mutates the original object, a warning is raised.
        """
        warn(
            "Setting property 'assay_names' is an in-place operation, use 'set_assay_names' instead",
            UserWarning,
        )
        self.set_assay_names(names, in_place=True)

    ################################
    ######>> assay getters <<#######
    ################################

    def get_assay(self, assay: int | str) -> Any:
        """Convenience method to access an :py:attr:`~summarizedexperiment.BaseSE.BaseSE.assays` by name or index.

        Args:
            assay:
                Name or index position of the assay.

        Raises:
            AttributeError:
                If the assay name does not exist.
            IndexError:
                If index is greater than the number of assays.

        Returns:
            Experiment data.
        """
        if isinstance(assay, int):
            if assay < 0:
                raise IndexError("Index cannot be negative.")

            if assay > len(self.get_assay_names()):
                raise IndexError("Index greater than the number of assays.")

            return self.assays[self.get_assay_names()[assay]]
        elif isinstance(assay, str):
            if assay not in self._assays:
                raise AttributeError(f"Assay: {assay} does not exist.")

            return self._assays[assay]

        raise TypeError(f"'assay' must be a string or integer, provided '{type(assay)}'.")

    def assay(self, assay: int | str) -> Any:
        """Alias for :py:attr:`~assay`. For backwards compatibility"""
        return self.get_assay(assay)

    def set_assay(self, name: str | int, assay: Any, in_place: bool = False) -> BaseSE:
        """Add or replace :py:attr:`~summarizedexperiment.BaseSE.BaseSE.assays`'s.

        Args:
            name:
                New or existing assay name.

                Alternatively, may provide an index position of the assay
                to replace.

            assay:
                A 2-dimensional matrix represented as either
                :py:class:`~numpy.ndarray` or :py:class:`~scipy.sparse.spmatrix`.

                Alternatively, you may use any 2-dimensional matrix that has
                the ``shape`` property and implements the slice operation
                using the ``__getitem__`` dunder method.

                Dimensions of the matrix must match the shape of the
                current experiment (number of rows, number of columns).

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        if assay.shape != self.shape:
            raise ValueError("Provided assay does not match the dimensions of the experiment.")

        output = self._define_output(in_place)
        if in_place is False:
            output._assays = output._assays.copy()

        if isinstance(name, int):
            if name > len(output._assays):
                raise IndexError("'name' is greather than the number of assays.")

            if name < 0:
                raise ValueError("'name' cannot be less than 0.")

            output._assays[output.get_assay_names()[name]] = assay
        elif isinstance(name, str):
            output._assays[name] = assay
        else:
            raise ValueError("'name' must be either a string or an index value.")
        return output

    ##########################
    ######>> slicers <<#######
    ##########################

    def _normalize_row_slice(self, rows: str | int | bool | Sequence):
        _scalar = None
        if not (isinstance(rows, slice) and rows == slice(None)):
            rows, _scalar = ut.normalize_subscript(rows, len(self._rows), self._row_names)

        return rows, _scalar

    def _normalize_column_slice(self, columns: str | int | bool | Sequence):
        _scalar = None
        if not (isinstance(columns, slice) and columns == slice(None)):
            columns, _scalar = ut.normalize_subscript(columns, len(self._cols), self._column_names)

        return columns, _scalar

    def subset_assays(
        self,
        rows: str | int | bool | Sequence | None,
        columns: str | int | bool | Sequence | None,
    ) -> dict[str, Any]:
        """Subset all assays by the slice defined by rows and columns.

        If both ``row_indices`` and ``col_indices`` are None, a shallow copy of the
        current assays is returned.

        Args:
            rows:
                Row indices to subset.

                Integer indices, a boolean filter, or (if the current object is
                named) names specifying the ranges to be extracted, see
                :py:meth:`~biocutils.normalize_subscript.normalize_subscript`.

            columns:
                Column indices to subset.

                Integer indices, a boolean filter, or (if the current object is
                named) names specifying the ranges to be extracted, see
                :py:meth:`~biocutils.normalize_subscript.normalize_subscript`.

        Returns:
            Sliced experiment data.
        """

        if rows is None and columns is None:
            warnings.warn("No slice is provided, this returns a copy of all assays!")
            return self.assays.copy()

        if rows is None:
            rows = slice(None)

        if columns is None:
            columns = slice(None)

        rows, _ = self._normalize_row_slice(rows)
        columns, _ = self._normalize_column_slice(columns)

        new_assays = OrderedDict()
        for asy, mat in self.assays.items():
            if not (isinstance(rows, slice) and rows == slice(None)):
                mat = mat[rows, :]

            if not (isinstance(columns, slice) and columns == slice(None)):
                mat = mat[:, columns]

            new_assays[asy] = mat

        return new_assays

    def _generic_slice(
        self,
        rows: str | int | bool | Sequence | None,
        columns: str | int | bool | Sequence | None,
    ) -> SliceResult:
        """Slice ``SummarizedExperiment`` along the rows and/or columns, based on their indices or names.

        Args:
            rows:
                Rows to be extracted.

                Integer indices, a boolean filter, or (if the current object is
                named) names specifying the ranges to be extracted, see
                :py:meth:`~biocutils.normalize_subscript.normalize_subscript`.

            columns:
                Columns to be extracted.

                Integer indices, a boolean filter, or (if the current object is
                named) names specifying the ranges to be extracted, see
                :py:meth:`~biocutils.normalize_subscript.normalize_subscript`.

        Returns:
            The sliced tuple containing the new rows, columns, assays and realized indices
            for use in downstream methods.
        """

        new_rows = self.row_data
        new_cols = self.column_data
        new_row_names = self._row_names
        new_col_names = self._column_names
        new_assays = {}

        if rows is None:
            rows = slice(None)

        if columns is None:
            columns = slice(None)

        if not (isinstance(rows, slice) and rows == slice(None)):
            rows, _ = self._normalize_row_slice(rows=rows)
            new_rows = ut.subset(new_rows, rows)

            if new_row_names is not None:
                new_row_names = ut.subset_sequence(new_row_names, rows)

        if not (isinstance(columns, slice) and columns == slice(None)) and self.column_data is not None:
            columns, _ = self._normalize_column_slice(columns=columns)
            new_cols = ut.subset(new_cols, columns)

            if new_col_names is not None:
                new_col_names = ut.subset_sequence(new_col_names, columns)

        new_assays = self.subset_assays(rows=rows, columns=columns)

        return SliceResult(new_rows, new_cols, new_assays, new_row_names, new_col_names, rows, columns)

    def get_slice(
        self,
        rows: str | int | bool | Sequence | None,
        columns: str | int | bool | Sequence | None,
    ) -> BaseSE:
        """Alias for :py:attr:`~__getitem__`, for back-compatibility."""

        slicer = self._generic_slice(rows=rows, columns=columns)

        current_class_const = type(self)
        return current_class_const(
            assays=slicer.assays,
            row_data=slicer.rows,
            column_data=slicer.columns,
            row_names=slicer.row_names,
            column_names=slicer.column_names,
            metadata=self._metadata,
        )

    def __getitem__(
        self,
        args: int | str | Sequence | tuple,
    ) -> BaseSE:
        """Subset a ``SummarizedExperiment``.

        Args:
            args:
                Integer indices, a boolean filter, or (if the current object is
                named) names specifying the ranges to be extracted, see
                :py:meth:`~biocutils.normalize_subscript.normalize_subscript`.

                Alternatively a tuple of length 1. The first entry specifies
                the rows to retain based on their names or indices.

                Alternatively a tuple of length 2. The first entry specifies
                the rows to retain, while the second entry specifies the
                columns to retain, based on their names or indices.

        Raises:
            ValueError:
                If too many or too few slices provided.

        Returns:
            Same type as caller with the sliced rows and columns.
        """
        if not isinstance(args, tuple):
            return self.get_slice(args, slice(None))

        if isinstance(args, tuple):
            if len(args) == 0:
                raise ValueError("At least one slicing argument must be provided.")

            if len(args) == 1:
                return self.get_slice(args[0], slice(None))
            elif len(args) == 2:
                return self.get_slice(args[0], args[1])
            else:
                raise ValueError(f"`{type(self).__name__}` only supports 2-dimensional slicing.")

    ################################
    ######>> AnnData interop <<#####
    ################################

    def to_anndata(self, coerce_metadata: bool = True):
        """Transform :py:class:`~BaseSE`-like into a :py:class:`~anndata.AnnData` representation.

        Args:
            coerce_metadata:
                Whether to recursively convert :py:class:`~biocutils.NamedList.NamedList`
                containers in ``metadata`` into plain ``dict`` objects for
                ``AnnData.uns``. When ``True``, unnamed or empty-named entries are
                assigned positional names (``item1``, ``item2``, ...), and duplicate
                names are disambiguated with numeric suffixes (``.1``, ``.2``, ...),
                emitting a ``UserWarning`` in each case. When ``False``, ``metadata``
                is passed directly to ``AnnData``.

                Defaults to ``True``.

        Returns:
            An ``AnnData`` representation of the experiment.
        """
        from anndata import AnnData
        from delayedarray import (
            DelayedArray,
            is_sparse,
            to_dense_array,
            to_scipy_sparse_matrix,
        )

        layers = OrderedDict()
        for asy, mat in self.assays.items():
            if isinstance(mat, DelayedArray) or issubclass(type(mat), DelayedArray):
                if is_sparse(mat):
                    warnings.warn(
                        "Converting delayedarray into sparse, may require more memory",
                        RuntimeWarning,
                    )

                    mat = to_scipy_sparse_matrix(mat)
                else:
                    warnings.warn(
                        "Converting delayedarray into dense, may require more memory",
                        RuntimeWarning,
                    )
                    mat = to_dense_array(mat)

            layers[asy] = mat.transpose()

        trows = self._rows.to_pandas()
        if self._row_names is not None:
            trows.index = self._row_names

        tcols = self._cols.to_pandas()
        if self._column_names is not None:
            tcols.index = self._column_names
        elif tcols.empty:
            tcols.index = range(self._shape[1])

        obj = AnnData(
            obs=tcols,
            var=trows,
            uns=_sanitize_metadata_for_anndata(self.metadata) if coerce_metadata else self.metadata,
            layers=layers,
        )

        return obj

    ##########################################
    ######>> col/row data accessors <<########
    ##########################################

    def get_column_data_column(self, column: str) -> Any:
        """Access a column from the ``column_data``.

        Args:
            column:
                Name of the column to retrieve.

        Returns:
            The content of the column.
        """
        return self._cols.get_column(column)

    def set_column_data_column(self, column: str, value: Any, in_place: bool = False) -> BaseSE:
        """Set or replace a column in ``column_data``.

        Args:
            column:
                Name of the column to set.

            value:
                Values for the column. Must match the number of samples (columns).

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        output = self._define_output(in_place)
        output._cols = output._cols.set_column(column, value, in_place=in_place)
        return output

    def get_row_data_column(self, column: str) -> Any:
        """Access a column from the ``row_data``.

        Args:
            column:
                Name of the column to retrieve.

        Returns:
            The content of the column.
        """
        return self._rows.get_column(column)

    def set_row_data_column(self, column: str, value: Any, in_place: bool = False) -> BaseSE:
        """Set or replace a column in ``row_data``.

        Args:
            column:
                Name of the column to set.

            value:
                Values for the column. Must match the number of features (rows).

            in_place:
                Whether to modify the ``BaseSE`` in place.

        Returns:
            A modified ``BaseSE`` object, either as a copy of the original
            or as a reference to the (in-place-modified) original.
        """
        output = self._define_output(in_place)
        output._rows = output._rows.set_column(column, value, in_place=in_place)
        return output
