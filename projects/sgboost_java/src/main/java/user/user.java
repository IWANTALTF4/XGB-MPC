package user;

import SHE.SHE;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.math.BigInteger;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import utils.utils;
import experiment.Args;

public class user {
    private SHE SHE;
    private BigInteger[] r;
    private LinkedHashMap<String, BigInteger[]> EncFeatureInformation;
    private BigInteger[][] resposething;
    private double[][] treeweight;
    private String[] localDataTags;
    private double[][] rawData;
    private double[] localDataY;
    private int dataNumber;
    private int DataDims;
    private int maxGH = 100;
    public int thread_num = 8;

    private void RecieveSHE(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        this.SHE = (SHE)objectInputStream.readObject();
        this.r = new BigInteger[2];
        this.r = (BigInteger[])objectInputStream.readObject();
        utils.closeSocketClient(socket);
    }

    private void SendEncInformation(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        objectOutputStream.writeObject(this.EncFeatureInformation);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.SHE);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.dataNumber);
        objectOutputStream.flush();
        utils.closeSocketClient(socket);
    }

    private ConcurrentHashMap<Integer, BigInteger> RecieveEncInformation(String URL2, int port) throws IOException, ClassNotFoundException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        Socket socket = serverSocket.accept();
        System.out.println("\u8fde\u63a5\u5efa\u7acb\uff1a" + socket.getInetAddress() + ":" + socket.getLocalPort());
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ConcurrentHashMap AllEncFeatureInformation = (ConcurrentHashMap)objectInputStream.readObject();
        utils.closeSocketClient(socket);
        serverSocket.close();
        return AllEncFeatureInformation;
    }

    public BigInteger GenerateBigInteger(int lenth) {
        Random rnd = new Random();
        BigInteger a = new BigInteger(lenth, rnd);
        int b = Math.abs(a.intValue());
        BigInteger c = new BigInteger(String.valueOf(b));
        return c;
    }

    private void SHEEncryption() {
        this.EncFeatureInformation = new LinkedHashMap();
        for (int i = 0; i < this.DataDims - 1; ++i) {
            BigInteger[] a = new BigInteger[this.dataNumber];
            for (int j = 0; j < this.dataNumber; ++j) {
                BigInteger r0 = this.GenerateBigInteger(1024);
                BigInteger r1 = this.GenerateBigInteger(1024);
                a[j] = BigInteger.valueOf((long)(this.rawData[j][i] * (double)this.maxGH)).add(r0.multiply(this.r[0])).add(r1.multiply(this.r[1]));
            }
            this.EncFeatureInformation.put(this.localDataTags[i], a);
        }
    }

    private void readData(String pathName, int dataNumber, int DataDims) throws IOException {
        this.dataNumber = dataNumber;
        this.DataDims = DataDims;
        Map<String[], double[][]> map = utils.readDataFromFile(dataNumber, DataDims, pathName);
        this.localDataTags = map.keySet().iterator().next();
        this.rawData = map.entrySet().iterator().next().getValue();
        this.localDataY = new double[dataNumber];
        for (int i = 0; i < this.dataNumber; ++i) {
            this.localDataY[i] = this.rawData[i][this.DataDims - 1];
        }
    }

    public static void main(String[] args) throws ClassNotFoundException, IOException {
        user user2 = new user();
        String host = Args.text("host", "127.0.0.1");
        user2.RecieveSHE(host, Args.integer("user-param-port", 2024));
        user2.readData(Args.text("test.path", "/SGBoost/sources/Credit-4/test"), Args.integer("test-rows", 6000), Args.integer("test-dims", 18));
        long startTime = System.currentTimeMillis();
        user2.SHEEncryption();
        user2.SendEncInformation(host, Args.integer("user-csp-port", 2025));
        ConcurrentHashMap<Integer, BigInteger> AllEncFeatureInformation = user2.RecieveEncInformation(host, Args.integer("user-result-port", 2026));
        long endTime = System.currentTimeMillis();
        System.out.println("\u7a0b\u5e8f\u8fd0\u884c\u65f6\u95f4\uff1a" + (endTime - startTime) + "ms");
        double accuracy = 0.0;
        for (int i = 0; i < AllEncFeatureInformation.size(); ++i) {
            double weight = user2.SHE.SHEDecryption(AllEncFeatureInformation.get(i)).doubleValue();
            int y_pred = (int)Math.round(1.0 / (1.0 + Math.exp(-weight)));
            if ((int)user2.localDataY[i] != y_pred) continue;
            accuracy += 1.0;
        }
        System.out.println("\u51c6\u786e\u5ea6:" + accuracy / (double)user2.dataNumber);
    }
}
