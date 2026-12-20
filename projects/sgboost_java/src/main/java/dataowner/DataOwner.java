package dataowner;

import FE.FE;
import SHE.SHE;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.math.BigInteger;
import java.net.Socket;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import utils.utils;
import experiment.Args;

public class DataOwner {
    public static int PARAMS_N = 3;
    public int dataNumbers;
    public int dataDims;
    public FE FE;
    private SHE SHE;
    private BigInteger[] r;
    private String DosName;
    private LinkedHashMap<String, double[]> BuckteSplictInformation;
    private LinkedHashMap<String, BigInteger[]> EncBuckteSplictInformation;
    private LinkedHashMap<String, int[][]> BucketOrganized;
    private LinkedHashMap<String, int[][]> BucketCSP;
    private LinkedHashMap<String, BigInteger[]> KeyDer;
    private LinkedHashMap<String, String> LocalDataTags;
    private double[][] rawDatas;
    private String[] localDataTags;
    private int minSampleNumber;
    private int binNumbers = 32;
    private int maxGH = 100;

    private void readDataAndPreprocessing(String pathName) {
        System.out.println("\u9884\u5904\u7406\u672c\u5730\u6570\u636e......");
        Map<String[], double[][]> map = utils.readDataFromFile(this.dataNumbers, this.dataDims, pathName);
        this.localDataTags = map.keySet().iterator().next();
        this.rawDatas = map.entrySet().iterator().next().getValue();
        LinkedHashMap<String, int[][]> map1 = this.processingData();
        this.BucketSS(map1);
        System.out.println("\u672c\u5730\u6570\u636e\u4fe1\u606f\u79d8\u5bc6\u5206\u6876\u5904\u7406\u5b8c\u6bd5");
    }

    private BigInteger[] InttoBigInteger(int[] BucktInformation) {
        BigInteger[] Bucket = new BigInteger[BucktInformation.length];
        for (int i = 0; i < BucktInformation.length; ++i) {
            Bucket[i] = BigInteger.valueOf(BucktInformation[i]);
        }
        return Bucket;
    }

    private BigInteger[] InnerBY(int[][] BucketInformation) {
        BigInteger[] result = new BigInteger[BucketInformation.length];
        for (int i = 0; i < BucketInformation.length; ++i) {
            BigInteger[] Bucket = this.InttoBigInteger(BucketInformation[i]);
            result[i] = this.FE.InnerProduct(Bucket);
        }
        return result;
    }

    private void caculateKeyDer() {
        this.KeyDer = new LinkedHashMap();
        Integer i = 0;
        while (i < this.BucketCSP.size()) {
            int len = this.BucketCSP.get(this.DosName + i).length;
            int[][] BucketInformation = new int[len][this.dataNumbers];
            BucketInformation = this.BucketCSP.get(this.DosName + i);
            BigInteger[] Bucket = this.InnerBY(BucketInformation);
            this.KeyDer.put(this.DosName + i, Bucket);
            Integer n = i;
            i = i + 1;
        }
        System.out.println("CSP\u5206\u6876\u52a0\u5bc6\u5904\u7406\u5b8c\u6bd5");
    }

    private void sendBuckettoCSP(String URL2, int port) throws IOException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        objectOutputStream.writeObject(this.BucketCSP);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.KeyDer);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.EncBuckteSplictInformation);
        objectOutputStream.flush();
        System.out.println("\u5411CSP\u53d1\u9001\u79d8\u5bc6\u6876\u4fe1\u606f\u5b8c\u6210");
        utils.closeSocketClient(socket);
    }

    private double[][] NumpyT(double[][] Datas) {
        double[][] DatasT = new double[Datas[0].length][Datas.length];
        for (int i = 0; i < Datas[0].length; ++i) {
            for (int j = 0; j < Datas.length; ++j) {
                DatasT[i][j] = Datas[j][i];
            }
        }
        return DatasT;
    }

    public static Integer[] sort(final double[] arr) {
        Integer[] index = new Integer[arr.length];
        for (int i = 0; i < arr.length; ++i) {
            index[i] = i;
        }
        Arrays.sort(index, new Comparator<Integer>(){

            @Override
            public int compare(Integer o1, Integer o2) {
                if (arr[o1] > arr[o2]) {
                    return 1;
                }
                if (arr[o1] < arr[o2]) {
                    return -1;
                }
                return 0;
            }
        });
        Integer[] a = new Integer[index.length];
        for (int i = 0; i < index.length; ++i) {
            a[index[i].intValue()] = i;
        }
        return a;
    }

    private int[][] constructBins(Integer[] index) {
        int[][] BinIndex = new int[this.binNumbers][this.dataNumbers];
        for (int i = 0; i < this.binNumbers; ++i) {
            for (int j = 0; j < this.dataNumbers; ++j) {
                BinIndex[i][j] = i * this.dataNumbers / this.binNumbers <= index[j] && index[j] < (i + 1) * this.dataNumbers / this.binNumbers ? 1 : 0;
            }
        }
        return BinIndex;
    }

    private int[][] constructOnehotBins(double[] rawdata, List<Double> IndexNumber) {
        int[][] BinIndex = new int[IndexNumber.size() - 1][this.dataNumbers];
        for (int i = 0; i < IndexNumber.size() - 1; ++i) {
            for (int j = 0; j < this.dataNumbers; ++j) {
                BinIndex[i][j] = IndexNumber.get(i) <= rawdata[j] && rawdata[j] < IndexNumber.get(i + 1) ? 1 : 0;
            }
        }
        return BinIndex;
    }

    private LinkedHashMap<String, int[][]> processingData() {
        LinkedHashMap<String, int[][]> map = new LinkedHashMap<String, int[][]>();
        this.BuckteSplictInformation = new LinkedHashMap();
        double[][] rawDatasT = this.NumpyT(this.rawDatas);
        Integer i = 0;
        while (i < rawDatasT.length) {
            List<Double> indexNumber = utils.countNumber(rawDatasT[i]);
            if (indexNumber.size() < this.binNumbers) {
                double[] splictfeture = new double[indexNumber.size()];
                Integer j = 1;
                while (j < indexNumber.size() + 1) {
                    splictfeture[j.intValue() - 1] = indexNumber.get(j - 1);
                    Integer n = j;
                    j = j + 1;
                }
                this.BuckteSplictInformation.put(this.DosName + i, splictfeture);
                int[][] BinIndex = this.constructOnehotBins(rawDatasT[i], indexNumber);
                map.put(this.DosName + i, BinIndex);
            } else {
                Integer[] index = DataOwner.sort(rawDatasT[i]);
                double[] splictfeture = new double[this.binNumbers];
                LinkedHashMap<Integer, Integer> a = new LinkedHashMap<Integer, Integer>();
                for (int j = 0; j < index.length; ++j) {
                    a.put(index[j], j);
                }
                for (int k = 0; k < this.binNumbers; ++k) {
                    double intVals;
                    splictfeture[k] = intVals = rawDatasT[i][(Integer)a.get((k + 1) * this.dataNumbers / this.binNumbers - 1)];
                }
                this.BuckteSplictInformation.put(this.DosName + i, splictfeture);
                int[][] BinIndex = this.constructBins(index);
                map.put(this.DosName + i, BinIndex);
            }
            Integer n = i;
            i = i + 1;
        }
        return map;
    }

    private void BucketSS(LinkedHashMap<String, int[][]> map) {
        this.BucketOrganized = new LinkedHashMap();
        this.BucketCSP = new LinkedHashMap();
        Integer i = 0;
        while (i < map.size()) {
            String Name = this.DosName + i;
            int[][] data = map.get(Name);
            int[][] BinIndexOg = new int[data.length][this.dataNumbers];
            int[][] BinIndexCSP = new int[data.length][this.dataNumbers];
            for (int j = 0; j < data.length; ++j) {
                for (int k = 0; k < this.dataNumbers; ++k) {
                    if (data[j][k] == 1) {
                        BinIndexOg[j][k] = 0;
                        BinIndexCSP[j][k] = 0;
                        continue;
                    }
                    if (Math.random() < 0.5) {
                        BinIndexOg[j][k] = 1;
                        BinIndexCSP[j][k] = 0;
                        continue;
                    }
                    BinIndexOg[j][k] = 0;
                    BinIndexCSP[j][k] = 1;
                }
            }
            this.BucketOrganized.put(Name, BinIndexOg);
            this.BucketCSP.put(Name, BinIndexCSP);
            Integer n = i;
            i = i + 1;
        }
    }

    public BigInteger GenerateBigInteger(int lenth) {
        Random rnd = new Random();
        BigInteger a = new BigInteger(lenth, rnd);
        int b = Math.abs(a.intValue());
        BigInteger c = new BigInteger(String.valueOf(b));
        return c;
    }

    private void EncFeture() {
        this.EncBuckteSplictInformation = new LinkedHashMap();
        for (String i : this.BuckteSplictInformation.keySet()) {
            double[] splictfeture = this.BuckteSplictInformation.get(i);
            BigInteger[] Encsplictfeture = new BigInteger[splictfeture.length];
            for (int j = 0; j < splictfeture.length; ++j) {
                BigInteger r0 = this.GenerateBigInteger(10);
                BigInteger r1 = this.GenerateBigInteger(10);
                Encsplictfeture[j] = BigInteger.valueOf((long)(-splictfeture[j] * (double)this.maxGH)).add(r0.multiply(this.r[0])).add(r1.multiply(this.r[1]));
            }
            this.EncBuckteSplictInformation.put(i, Encsplictfeture);
        }
    }

    private void createSocketAndReceiveParams(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        this.FE = (FE)objectInputStream.readObject();
        System.out.println("\u4eceOrganizer\u63a5\u6536\u53c2\u6570\u5b8c\u6210");
        this.SHE = (SHE)objectInputStream.readObject();
        this.r = new BigInteger[2];
        this.r = (BigInteger[])objectInputStream.readObject();
        System.out.println("\u4eceOrganizer\u63a5\u6536\u5b89\u5168\u670d\u52a1\u5bc6\u94a5\u5b8c\u6210");
        objectOutputStream.writeObject(this.BucketOrganized);
        objectOutputStream.flush();
        System.out.println("\u5411Organizer\u53d1\u9001\u79d8\u5bc6\u6876\u4fe1\u606f\u5b8c\u6210");
        objectOutputStream.writeObject(this.BuckteSplictInformation);
        objectOutputStream.flush();
        System.out.println("\u5411Organizer\u53d1\u9001\u5206\u88c2\u5177\u4f53\u4fe1\u606f\u5b8c\u6210");
        this.LocalDataTags = new LinkedHashMap();
        for (int i = 0; i < this.localDataTags.length; ++i) {
            this.LocalDataTags.put(this.DosName + i, this.localDataTags[i]);
        }
        objectOutputStream.writeObject(this.LocalDataTags);
        objectOutputStream.flush();
        System.out.println("\u5411Organizer\u53d1\u9001\u5206\u88c2\u5177\u4f53\u4fe1\u606f\u5b8c\u6210");
        utils.closeSocketClient(socket);
    }

    public static void main(String[] args) throws InterruptedException, IOException {
        experiment.Experiment.begin();
        int ownerCount = Args.integer("owners", PARAMS_N);
        int selected = Args.integer("owner", -1);
        int[] dims = Args.integers("dims", new int[]{6, 6, 6});
        int first = selected >= 0 ? selected : 0;
        int last = selected >= 0 ? selected + 1 : ownerCount;
        for (int i = first; i < last; ++i) {
            String pathName = Args.text("owner" + i + ".path", Args.text("path", "/SGBoost/sources/Credit-4/party" + (i + 1)));
            DataOwner dataOwner = new DataOwner();
            dataOwner.DosName = "Dos" + i;
            dataOwner.dataNumbers = Args.integer("rows", 24000);
            dataOwner.dataDims = dims[Math.min(i, dims.length - 1)];
            dataOwner.binNumbers = Args.integer("bins", dataOwner.binNumbers);
            dataOwner.readDataAndPreprocessing(pathName);
            try {
                dataOwner.createSocketAndReceiveParams(Args.text("host", "127.0.0.1"), Args.integer("owner-param-port", 8123));
            }
            catch (IOException | ClassNotFoundException e) {
                e.printStackTrace();
            }
            dataOwner.EncFeture();
            dataOwner.caculateKeyDer();
            try {
                dataOwner.sendBuckettoCSP(Args.text("host", "127.0.0.1"), Args.integer("csp-port", 2020));
                continue;
            }
            catch (IOException e) {
                e.printStackTrace();
            }
        }
        if(experiment.Experiment.enabled())experiment.Experiment.ownerIdle();
        else if (selected < 0) Thread.sleep(300000L);
    }
}
