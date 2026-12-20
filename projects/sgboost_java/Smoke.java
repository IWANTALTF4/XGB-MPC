import FE.FE;
import SHE.SHE;
import XGBoost.xgboost;
import java.math.BigInteger;
import java.math.BigDecimal;

public class Smoke {
    public static void main(String[] args) {
        SHE s = new SHE();
        s.SHEInitialization(512, 80, 128);
        BigInteger a = s.SHEEncryption(BigInteger.valueOf(7));
        BigInteger b = s.SHEEncryption(BigInteger.valueOf(9));
        if (!s.SHEDecryption(a.add(b)).equals(BigInteger.valueOf(16))) throw new AssertionError("SHE sum");
        if (!s.SHEDecryption(a.multiply(b)).equals(BigInteger.valueOf(63))) throw new AssertionError("SHE product");
        FE fe = new FE(); fe.FEInitialization(128,4);
        BigInteger[] x = {BigInteger.ONE,BigInteger.valueOf(2),BigInteger.valueOf(3),BigInteger.valueOf(4)};
        BigInteger[] y = {BigInteger.ZERO,BigInteger.ONE,BigInteger.ONE,BigInteger.ZERO};
        BigInteger z = fe.FEDecryption(fe.FEEncryption(x),y,fe.InnerProduct(y));
        if (!z.equals(fe.g.modPow(BigInteger.valueOf(5),fe.p))) throw new AssertionError("FE inner product");
        xgboost model = new xgboost();
        model.modelInit(2,1,1,.3,BigDecimal.ONE,1,0);
        model.TrueY = new double[]{0,1}; model.caculategh();
        if (model.gradient[0].compareTo(new BigDecimal(".5")) != 0 ||
            model.gradient[1].compareTo(new BigDecimal("-.5")) != 0) throw new AssertionError("gradient");
        System.out.println("PASS: SHE add/multiply, FE inner product, XGBoost gradient");
    }
}
