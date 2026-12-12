/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>

#include <roaring/roaring.h>
#include <cstdlib>
#include <cstring>

namespace faiss {

/***********************************************************************
 * IDSelectorRange
 ***********************************************************************/

IDSelectorRange::IDSelectorRange(idx_t imin, idx_t imax, bool assume_sorted)
        : imin(imin), imax(imax), assume_sorted(assume_sorted) {}

bool IDSelectorRange::is_member(idx_t id) const {
    return id >= imin && id < imax;
}

void IDSelectorRange::find_sorted_ids_bounds(
        size_t list_size,
        const idx_t* ids,
        size_t* jmin_out,
        size_t* jmax_out) const {
    FAISS_ASSERT(assume_sorted);
    if (list_size == 0 || imax <= ids[0] || imin > ids[list_size - 1]) {
        *jmin_out = *jmax_out = 0;
        return;
    }
    // bisection to find imin
    if (ids[0] >= imin) {
        *jmin_out = 0;
    } else {
        size_t j0 = 0, j1 = list_size;
        while (j1 > j0 + 1) {
            size_t jmed = (j0 + j1) / 2;
            if (ids[jmed] >= imin) {
                j1 = jmed;
            } else {
                j0 = jmed;
            }
        }
        *jmin_out = j1;
    }
    // bisection to find imax
    if (*jmin_out == list_size || ids[*jmin_out] >= imax) {
        *jmax_out = *jmin_out;
    } else {
        size_t j0 = *jmin_out, j1 = list_size;
        while (j1 > j0 + 1) {
            size_t jmed = (j0 + j1) / 2;
            if (ids[jmed] >= imax) {
                j1 = jmed;
            } else {
                j0 = jmed;
            }
        }
        *jmax_out = j1;
    }
}

/***********************************************************************
 * IDSelectorArray
 ***********************************************************************/

IDSelectorArray::IDSelectorArray(size_t n, const idx_t* ids) : n(n), ids(ids) {}

bool IDSelectorArray::is_member(idx_t id) const {
    for (idx_t i = 0; i < n; i++) {
        if (ids[i] == id) {
            return true;
        }
    }
    return false;
}

/***********************************************************************
 * IDSelectorBatch
 ***********************************************************************/

IDSelectorBatch::IDSelectorBatch(size_t n, const idx_t* indices) {
    nbits = 0;
    while (n > ((idx_t)1 << nbits)) {
        nbits++;
    }
    nbits += 5;
    // for n = 1M, nbits = 25 is optimal, see P56659518

    mask = ((idx_t)1 << nbits) - 1;
    bloom.resize((idx_t)1 << (nbits - 3), 0);
    for (idx_t i = 0; i < n; i++) {
        idx_t id = indices[i];
        set.insert(id);
        id &= mask;
        bloom[id >> 3] |= 1 << (id & 7);
    }
}

bool IDSelectorBatch::is_member(idx_t i) const {
    long im = i & mask;
    if (!(bloom[im >> 3] & (1 << (im & 7)))) {
        return 0;
    }
    return set.count(i);
}

/***********************************************************************
 * IDSelectorBitmap
 ***********************************************************************/

IDSelectorBitmap::IDSelectorBitmap(size_t n, const uint8_t* bitmap)
        : n(n), bitmap(bitmap) {}

bool IDSelectorBitmap::is_member(idx_t ii) const {
    uint64_t i = ii;
    if ((i >> 3) >= n) {
        return false;
    }
    return (bitmap[i >> 3] >> (i & 7)) & 1;
}

/***********************************************************************
 * IDSelectorRoaring
 ***********************************************************************/

IDSelectorRoaring::IDSelectorRoaring(size_t n_ids, const idx_t* ids) {
    ids_.reserve(n_ids);
    for (size_t i = 0; i < n_ids; ++i) {
        if (ids[i] >= 0 && static_cast<uint64_t>(ids[i]) <= 0xffffffffULL) {
            ids_.insert(static_cast<uint32_t>(ids[i]));
        }
    }
    n = ids_.size();
}

IDSelectorRoaring::IDSelectorRoaring(
        size_t nBytes,
        const uint8_t* frozenBytes) {
    n = nBytes;
    if (nBytes == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(frozenBytes != nullptr, "frozenBytes is nullptr");
    frozenOwned_.assign(frozenBytes, frozenBytes + nBytes);
    frozen = frozenOwned_.data();
    void* aligned = nullptr;
    if (posix_memalign(&aligned, 32, nBytes) == 0 && aligned != nullptr) {
        frozenAligned_.reset(aligned);
        std::memcpy(frozenAligned_.get(), frozenOwned_.data(), nBytes);
        const roaring_bitmap_t* view = roaring_bitmap_frozen_view(
                static_cast<const char*>(frozenAligned_.get()), nBytes);
        if (view != nullptr) {
            roaring_ = view;
            return;
        }
    }
    roaring_bitmap_t* owned = roaring_bitmap_portable_deserialize_safe(
            reinterpret_cast<const char*>(frozenOwned_.data()), nBytes);
    FAISS_THROW_IF_NOT_MSG(
            owned != nullptr,
            "IDSelectorRoaring: invalid CRoaring frozen/portable buffer");
    roaring_ = owned;
}

IDSelectorRoaring::~IDSelectorRoaring() {
    if (roaring_ != nullptr) {
        roaring_bitmap_free(static_cast<const roaring_bitmap_t*>(roaring_));
        roaring_ = nullptr;
    }
}

bool IDSelectorRoaring::is_member(idx_t id) const {
    if (id < 0 || static_cast<uint64_t>(id) > 0xffffffffULL) {
        return false;
    }
    const auto val = static_cast<uint32_t>(id);
    if (roaring_ != nullptr) {
        return roaring_bitmap_contains(
                static_cast<const roaring_bitmap_t*>(roaring_), val);
    }
    return ids_.count(val) != 0;
}

} // namespace faiss
