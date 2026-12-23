import numpy as np
from numpy.testing import assert_almost_equal
from image_similarity_measures import quality_metrics


def test_rmse(test_array1, test_array2):
    rmse = quality_metrics.rmse(test_array1, test_array2)
    assert_almost_equal(rmse, 0.0636659786105156)


def test_fsim(test_array1, test_array2):
    fsim = quality_metrics.fsim(test_array1, test_array2)
    assert_almost_equal(fsim, 0.6065146307254211)


def test_issm(test_array1, test_array2):
    issm = quality_metrics.issm(test_array1, test_array2)
    assert_almost_equal(issm, 0.133647886351807)


def test_psnr(test_array1, test_array2):
    psnr = quality_metrics.psnr(test_array1, test_array2)
    assert_almost_equal(psnr, 23.879422595287842)


def test_sam(test_array1, test_array2):
    sam = quality_metrics.sam(test_array1, test_array2)
    assert_almost_equal(sam, 89.24550823067034)


def test_sre(test_array1, test_array2):
    sre = quality_metrics.sre(test_array1, test_array2)
    # sre() casts inputs to float32; numpy 2 preserves float32 dtype through
    # linalg.norm, so the result has ~7 significant figures of precision only.
    assert_almost_equal(sre, 65.2174177232156, decimal=5)


def test_ssim(test_array1, test_array2):
    ssim = quality_metrics.ssim(test_array1, test_array2)
    assert_almost_equal(ssim, 0.6543283753736631)


def test_uiq_grayscale():
    image = np.arange(64, dtype=np.float32).reshape(8, 8)
    prediction = image + 3
    assert_almost_equal(quality_metrics.uiq(image, image), 1.0)
    assert_almost_equal(
        quality_metrics.uiq(image, prediction),
        quality_metrics.uiq(image[..., None], prediction[..., None]),
    )


def test_uiq(test_array1, test_array2):
    uiq = quality_metrics.uiq(test_array1, test_array2)
    assert_almost_equal(uiq, 0.4606513484076305)


def test_similarity_measure(test_array1, test_array2):
    sm = quality_metrics._similarity_measure(test_array1, test_array2, constant=1)
    assert sm.shape == (200, 200, 4)
    assert_almost_equal(sm.mean(), 8.02524196795888)


def test_gradient_magnitude(test_array1):
    gm = quality_metrics._gradient_magnitude(test_array1, img_depth=3)
    assert gm.shape == (200, 200, 4)
    np.testing.assert_array_equal(
        gm[0:3, 0, 0], np.array([0, 8.246211, 48.166378], dtype=np.float32)
    )
