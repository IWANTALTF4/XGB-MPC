package benchmark;

import FE.FE;
import java.math.BigInteger;
import java.util.Arrays;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;


public final class FEOptimizationBenchmark {
    private static BigInteger[] asBig(int[] values) {
        BigInteger[] result = new BigInteger[values.length];
        for (int i = 0; i < values.length; i++) result[i] = BigInteger.valueOf(values[i]);
        return result;
    }

    private static long timeLegacy(FE fe, BigInteger[] ciphertext, BigInteger[] mask, BigInteger sky, int rounds) {
        long start = System.nanoTime();
        BigInteger answer = null;
        for (int i = 0; i < rounds; i++) answer = fe.FEDecryption(ciphertext, mask, sky);
        if (answer == null) throw new AssertionError("legacy answer missing");
        return System.nanoTime() - start;
    }

    private static long timeOptimized(FE fe, BigInteger[] ciphertext, int[] mask, BigInteger sky, int rounds) {
        long start = System.nanoTime();
        BigInteger answer = null;
        for (int i = 0; i < rounds; i++) answer = fe.FEDecryption(ciphertext, mask, sky);
        if (answer == null) throw new AssertionError("optimized answer missing");
        return System.nanoTime() - start;
    }

    private static BigInteger[] legacyEncrypt(FE fe, BigInteger[] plaintext, int threads) {
        final int n = plaintext.length;
        final BigInteger[] result = new BigInteger[n + 1];
        final BigInteger r = fe.GenerateBigInteger(fe.k0);
        result[0] = fe.g.modPow(r, fe.p);
        final int block = n / Math.max(1, threads - 1);
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch latch = new CountDownLatch(threads);
        for (int worker = 0; worker < threads; worker++) {
            final int id = worker;
            pool.execute(() -> {
                int begin = id * block + 1;
                int end = id == threads - 1 ? n + 1 : (id + 1) * block + 1;
                for (int j = begin; j < end; j++) {
                    result[j] = fe.mpk[j - 1].modPow(r, fe.p)
                            .multiply(fe.g.modPow(plaintext[j - 1], fe.p)).mod(fe.p);
                }
                latch.countDown();
            });
        }
        try { latch.await(); } catch (InterruptedException error) {
            Thread.currentThread().interrupt(); throw new RuntimeException(error);
        }
        pool.shutdown();
        return result;
    }

    private static long timeLegacyEncryption(FE fe, BigInteger[] plaintext, int rounds) {
        long start = System.nanoTime();
        for (int i = 0; i < rounds; i++) legacyEncrypt(fe, plaintext, fe.thread_num);
        return System.nanoTime() - start;
    }

    private static long timeOptimizedEncryption(FE fe, BigInteger[] plaintext, int rounds) {
        long start = System.nanoTime();
        for (int i = 0; i < rounds; i++) fe.FEEncryption(plaintext);
        return System.nanoTime() - start;
    }

    public static void main(String[] args) {
        int[] rows = {256, 512, 1024, 2048};
        int rounds = 3;
        for (int n : rows) {
            FE fe = new FE();
            fe.FEInitialization(512, n);
            BigInteger[] plaintext = new BigInteger[n];
            int[] mask = new int[n];
            Arrays.fill(plaintext, BigInteger.ZERO);
            for (int i = 0; i < n; i++) mask[i] = (i % 3 == 0) ? 1 : 0;
            BigInteger[] ciphertext = fe.FEEncryption(plaintext);
            BigInteger[] maskBig = asBig(mask);
            BigInteger sky = fe.InnerProduct(maskBig);
            BigInteger legacy = fe.FEDecryption(ciphertext, maskBig, sky);
            BigInteger optimized = fe.FEDecryption(ciphertext, mask, sky);
            if (!legacy.equals(optimized)) throw new AssertionError("decryption mismatch at rows=" + n);

            timeLegacy(fe, ciphertext, maskBig, sky, 1);
            timeOptimized(fe, ciphertext, mask, sky, 1);
            long oldNanos = timeLegacy(fe, ciphertext, maskBig, sky, rounds);
            long newNanos = timeOptimized(fe, ciphertext, mask, sky, rounds);
            long oldEncrypt = timeLegacyEncryption(fe, plaintext, rounds);
            long newEncrypt = timeOptimizedEncryption(fe, plaintext, rounds);
            double oldMs = oldNanos / 1_000_000.0;
            double newMs = newNanos / 1_000_000.0;
            System.out.printf("rows=%d rounds=%d decrypt_legacy_ms=%.3f decrypt_optimized_ms=%.3f decrypt_speedup=%.2fx encrypt_legacy_ms=%.3f encrypt_optimized_ms=%.3f encrypt_speedup=%.2fx%n",
                    n, rounds, oldMs, newMs, oldMs / newMs,
                    oldEncrypt / 1_000_000.0, newEncrypt / 1_000_000.0,
                    oldEncrypt / (double)newEncrypt);
        }
    }
}
