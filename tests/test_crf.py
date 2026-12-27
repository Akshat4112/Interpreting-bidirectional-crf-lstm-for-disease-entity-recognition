import itertools
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
try:
    import tensorflow as tf
except ImportError:
    tf = None


@unittest.skipIf(tf is None, 'TensorFlow optional environment is not installed')
class CRFTests(unittest.TestCase):
    def setUp(self):
        from crf_layer import CRF
        self.layer = CRF(2)
        self.potentials = np.array([
            [[0.2, 1.2], [1.4, -0.5], [-0.8, 0.3], [3, -4]],
            [[1, -0.3], [0.2, 0.9], [0.6, -0.9], [-0.2, 1.1]],
        ], dtype='float32')
        self.trans = np.array([[0.3, -0.8], [0.7, -0.1]], dtype='float32')
        self.layer(tf.constant(self.potentials))
        self.layer.transitions.assign(self.trans)

    def brute_force(self, unary):
        paths = list(itertools.product(range(2), repeat=len(unary)))
        scores = [sum(unary[t, y] for t,y in enumerate(path)) +
                  sum(self.trans[a,b] for a,b in zip(path,path[1:])) for path in paths]
        return paths[int(np.argmax(scores))], np.logaddexp.reduce(scores), paths, scores

    def test_decoding_partition_and_gold_score_match_enumeration(self):
        for lengths in ([1, 4], [2, 3], [4, 4]):
            mask = tf.sequence_mask(lengths, 4)
            decoded = self.layer(tf.constant(self.potentials), mask=mask).numpy()
            norms = self.layer._log_norm(tf.constant(self.potentials), tf.constant(lengths)).numpy()
            gold = np.zeros((2,4),dtype='int32')
            expected_scores = []
            for i,length in enumerate(lengths):
                best, norm, paths, scores = self.brute_force(self.potentials[i,:length])
                self.assertEqual(list(decoded[i,:length]),list(best))
                self.assertAlmostEqual(float(norms[i]),float(norm),places=5)
                gold[i,:length] = paths[-1]
                expected_scores.append(scores[-1])
            actual = self.layer._seq_score(tf.constant(self.potentials), tf.constant(gold), tf.constant(lengths))
            np.testing.assert_allclose(actual.numpy(), expected_scores, atol=1e-6)

    def test_padding_and_batch_composition_do_not_change_real_tags(self):
        mask = tf.sequence_mask([2,4], 4)
        batch = self.layer(tf.constant(self.potentials),mask=mask).numpy()[0,:2]
        single = self.layer(tf.constant(self.potentials[:1,:2])).numpy()[0]
        changed = self.potentials.copy()
        changed[0,2:,:] = [[-99,99],[88,-88]]
        padded = self.layer(tf.constant(changed),mask=mask).numpy()[0,:2]
        np.testing.assert_array_equal(batch, single)
        np.testing.assert_array_equal(batch, padded)

    def test_length_one_and_invalid_masks(self):
        self.assertEqual(self.layer(tf.constant(self.potentials[:1,:1])).shape, (1,1))
        for mask in ([[False]*4], [[True,False,True,False]]):
            with self.assertRaises(tf.errors.InvalidArgumentError):
                self.layer(tf.constant(self.potentials[:1]), mask=tf.constant(mask))

    def test_likelihood_gradients_are_finite(self):
        unary = tf.Variable(self.potentials)
        with tf.GradientTape() as tape:
            self.layer(unary,mask=tf.sequence_mask([2,4],4))
            loss = self.layer.loss(tf.zeros((2,4),tf.int32),None)
        gradients = tape.gradient(loss,[unary,self.layer.transitions])
        self.assertTrue(np.isfinite(loss.numpy()))
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(np.all(np.isfinite(gradient.numpy())))

    def test_training_and_reload(self):
        from Train import build_bilstm_crf
        model = build_bilstm_crf(8, 3, 4)
        x = np.array([[1,2,0,0],[3,4,5,6]],dtype='int32')
        y = np.array([[0,1,0,0],[0,1,2,0]],dtype='int32')
        loss = model.train_on_batch(x,y)
        self.assertTrue(np.all(np.isfinite(loss)))
        expected = model.predict(x,verbose=0)
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root)/'model.keras')
            model.save(path)
            restored = tf.keras.models.load_model(path,compile=False)
            np.testing.assert_array_equal(restored.predict(x,verbose=0),expected)


if __name__ == '__main__':
    unittest.main()
