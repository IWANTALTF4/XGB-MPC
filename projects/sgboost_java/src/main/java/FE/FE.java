package FE;

import FE.CRTSet;
import java.io.Serializable;
import java.math.BigInteger;
import java.util.LinkedHashMap;
import java.util.Random;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class FE
implements Serializable {
    public int k0;
    public int k1;
    public int thread_num = Integer.getInteger("sgboost.threads", Math.min(64, Runtime.getRuntime().availableProcessors()));
    public BigInteger p;
    public BigInteger g;
    public BigInteger[] s;
    public BigInteger[] mpk;
    public LinkedHashMap<BigInteger, BigInteger> Sites;
    private transient ExecutorService executorService;

    private ExecutorService executor() {
        if (executorService == null || executorService.isShutdown()) {
            executorService = Executors.newFixedThreadPool(thread_num, task -> {
                Thread thread = new Thread(task, "sgboost-fe");
                thread.setDaemon(true);
                return thread;
            });
        }
        return executorService;
    }

    public void FEInitialization(int k0, int k1) {
        int i;
        Random rnd = new Random();
        this.p = BigInteger.probablePrime(k0, rnd);
        this.g = new BigInteger("2");
        this.s = new BigInteger[k1];
        this.mpk = new BigInteger[k1];
        for (i = 0; i < k1; ++i) {
            this.s[i] = this.GenerateBigInteger(k0);
        }
        for (i = 0; i < k1; ++i) {
            this.mpk[i] = this.g.modPow(this.s[i], this.p);
        }
        this.k0 = k0;
        this.k1 = k1;
    }

    public BigInteger GenerateBigInteger(int lenth) {
        Random rnd = new Random();
        BigInteger a = new BigInteger(lenth, rnd);
        int b = Math.abs(a.intValue());
        BigInteger c = new BigInteger(String.valueOf(b));
        return c;
    }

    public BigInteger[] FEEncryption(final BigInteger[] plaintext) {
        final BigInteger r = this.GenerateBigInteger(this.k0);
        final BigInteger[] Ct = new BigInteger[this.k1 + 1];
        Ct[0] = this.g.modPow(r, this.p);
        final int workers = Math.min(this.thread_num, this.k1);
        ExecutorService executorService = this.executor();
        Future<?>[] tasks = new Future<?>[workers];
        for (int worker = 0; worker < workers; worker++) {
            final int start = (int)((long)worker * k1 / workers);
            final int end = (int)((long)(worker + 1) * k1 / workers);
            tasks[worker] = executorService.submit(() -> {
                for (int index = start; index < end; index++) {
                    Ct[index + 1] = mpk[index].modPow(r, p).multiply(g.modPow(plaintext[index], p)).mod(p);
                }
            });
        }
        try {
            for (Future<?> task : tasks) task.get();
        } catch (InterruptedException error) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("FE encryption interrupted", error);
        } catch (ExecutionException error) {
            throw new IllegalStateException("FE encryption failed", error.getCause());
        }
        return Ct;
    }

    public BigInteger InnerProduct(BigInteger[] y) {
        BigInteger sky = new BigInteger("0");
        for (int i = 0; i < this.k1; ++i) {
            sky = sky.add(y[i].multiply(this.s[i]));
        }
        return sky;
    }

    public BigInteger FEDecryption(BigInteger[] ciphertext, BigInteger[] y, BigInteger sky) {
        BigInteger plaintext = new BigInteger("1");
        for (int i = 1; i < this.k1 + 1; ++i) {


            if (BigInteger.ONE.equals(y[i - 1])) {
                plaintext = plaintext.multiply(ciphertext[i]).mod(this.p);
            } else if (BigInteger.ZERO.equals(y[i - 1])) {
                continue;
            } else {
                plaintext = plaintext.multiply(ciphertext[i].modPow(y[i - 1], this.p)).mod(this.p);
            }
        }
        CRTSet x1 = new CRTSet();
        CRTSet y1 = new CRTSet();
        BigInteger inve = FE.inverse(ciphertext[0].modPow(sky, this.p), this.p, x1, y1);
        plaintext = plaintext.multiply(inve).mod(this.p);
        return plaintext;
    }


    public BigInteger FEDecryption(BigInteger[] ciphertext, int[] y, BigInteger sky) {
        BigInteger plaintext = BigInteger.ONE;
        for (int i = 1; i < this.k1 + 1; ++i) {
            if (y[i - 1] == 1) {
                plaintext = plaintext.multiply(ciphertext[i]).mod(this.p);
            } else if (y[i - 1] != 0) {
                plaintext = plaintext.multiply(ciphertext[i].modPow(BigInteger.valueOf(y[i - 1]), this.p)).mod(this.p);
            }
        }
        CRTSet x1 = new CRTSet();
        CRTSet y1 = new CRTSet();
        BigInteger inve = FE.inverse(ciphertext[0].modPow(sky, this.p), this.p, x1, y1);
        return plaintext.multiply(inve).mod(this.p);
    }

    public void DiscreteTable(int maxGH, int lenth) {
        int i;
        this.Sites = new LinkedHashMap();
        int maxlenth = maxGH * lenth / 2;
        BigInteger a = new BigInteger("1");
        this.Sites.put(a, new BigInteger("0"));
        for (i = 1; i < maxlenth; ++i) {
            a = a.multiply(this.g).mod(this.p);
            this.Sites.put(a, BigInteger.valueOf(i));
        }
        a = this.g.modPow(this.p.subtract(BigInteger.valueOf(maxlenth)), this.p);
        this.Sites.put(a, BigInteger.ONE.subtract(BigInteger.valueOf(maxlenth)));
        for (i = 1; i < maxlenth; ++i) {
            a = a.multiply(this.g).mod(this.p);
            this.Sites.put(a, BigInteger.ONE.subtract(BigInteger.valueOf(maxlenth)).add(BigInteger.valueOf(i)));
        }
    }

    public static BigInteger inverse(BigInteger a, BigInteger b, CRTSet x, CRTSet y) {
        if (b.equals(new BigInteger("0"))) {
            x.v = new BigInteger("1");
            y.v = new BigInteger("0");
            return a;
        }
        FE.inverse(b, a.mod(b), x, y);
        BigInteger c = y.v;
        y.v = x.v.subtract(a.divide(b).multiply(y.v));
        x.v = c;
        return x.v;
    }

    public static void main(String[] args) {
        FE she = new FE();
        she.FEInitialization(1024, 10000);
        BigInteger[] plaintext = new BigInteger[10000];
        for (int i = 0; i < 10000; ++i) {
            plaintext[i] = BigInteger.valueOf((long)(1000.0 * Math.random()));
        }
        long startTime = System.currentTimeMillis();
        BigInteger[] ciphertext = she.FEEncryption(plaintext);
        long endTime = System.currentTimeMillis();
        System.out.println("\u7a0b\u5e8f\u8fd0\u884c\u65f6\u95f4\uff1a" + (endTime - startTime) + "ms");
    }

    public int getK0() {
        return this.k0;
    }

    public void setK0(int k0) {
        this.k0 = k0;
    }

    public int getK1() {
        return this.k1;
    }

    public void setK1(int k1) {
        this.k1 = k1;
    }

    public BigInteger getP() {
        return this.p;
    }

    public void setP(BigInteger p) {
        this.p = p;
    }

    public BigInteger getG() {
        return this.g;
    }

    public void setG(BigInteger g) {
        this.g = g;
    }

    public BigInteger[] getS() {
        return this.s;
    }

    public void setS(BigInteger[] s) {
        this.s = s;
    }

    public BigInteger[] getMpk() {
        return this.mpk;
    }

    public void setMpk(BigInteger[] mpk) {
        this.mpk = mpk;
    }
}
