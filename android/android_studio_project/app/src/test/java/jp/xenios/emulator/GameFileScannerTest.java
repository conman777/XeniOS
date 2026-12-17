package jp.xenios.emulator;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.Arrays;
import java.util.Collections;
import java.util.Locale;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

public class GameFileScannerTest {
    private Locale originalLocale;
    private File tempRoot;

    @Before
    public void setUp() throws IOException {
        originalLocale = Locale.getDefault();
        tempRoot = File.createTempFile("xenios-games", "");
        assertTrue(tempRoot.delete());
        assertTrue(tempRoot.mkdirs());
    }

    @After
    public void tearDown() {
        Locale.setDefault(originalLocale);
        deleteRecursively(tempRoot);
    }

    @Test
    public void isGameFileUsesLocaleIndependentExtensionMatching() throws IOException {
        Locale.setDefault(new Locale("tr", "TR"));

        assertTrue(GameFileScanner.isGameFile(gameFile(new File(tempRoot, "HALO_REACH.ISO"), 1000L)));
        assertTrue(GameFileScanner.isGameFile(gameFile(new File(tempRoot, "default.XEX"), 1000L)));
        assertTrue(GameFileScanner.isGameFile(gameFile(new File(tempRoot, "archive.ZAR"), 1000L)));
    }

    @Test
    public void fileAccessCanChangeAfterTheLibraryScan() throws IOException {
        final File title = gameFile(new File(tempRoot, "title.iso"), 1000L);
        assertTrue(GameFileScanner.isReadableFile(title));
        assertTrue(title.delete());
        assertFalse(GameFileScanner.isReadableFile(title));
        assertFalse(GameFileScanner.isReadableFile(tempRoot));
        final File restricted = new File(tempRoot, "restricted.xex") {
            @Override public boolean isFile() { return true; }
            @Override public boolean canRead() { throw new SecurityException("storage removed"); }
        };
        assertFalse(GameFileScanner.isReadableFile(restricted));
        assertFalse(GameFileScanner.isGameFile(restricted));
    }

    @Test
    public void findNewestGameReturnsNewestCandidate() throws IOException {
        final File older = gameFile(new File(tempRoot, "older.iso"), 1000L);
        final File nestedDir = new File(tempRoot, "nested");
        assertTrue(nestedDir.mkdirs());
        final File newer = gameFile(new File(nestedDir, "newer.xex"), 2000L);

        assertEquals(newer, GameFileScanner.findNewestGame(Collections.singletonList(tempRoot)));
        assertTrue(older.exists());
    }

    @Test
    public void findNewestGameHandlesMissingRoots() {
        assertNull(GameFileScanner.findNewestGame(Arrays.asList(null, new File(tempRoot, "missing"))));
    }

    @Test
    public void listsGamesOnceAndRemembersAnOlderSelection() throws IOException {
        final File games = new File(tempRoot, "games");
        assertTrue(games.mkdir());
        final File older = gameFile(new File(games, "old.iso"), 1000L);
        final File newer = gameFile(new File(games, "new.zar"), 2000L);
        final File extracted = new File(games, "extracted");
        assertTrue(extracted.mkdir());
        final File boot = gameFile(new File(extracted, "DEFAULT.XEX"), 1500L);
        try (RandomAccessFile dll = new RandomAccessFile(new File(extracted, "module.xex"), "rw")) {
            dll.writeBytes("XEX2");
            dll.writeInt(8);
        }
        final java.util.List<File> files = GameFileScanner.findGames(Arrays.asList(games, tempRoot));
        assertEquals(Arrays.asList(newer, boot, older), files);
        assertEquals(older, GameFileScanner.selectGame(files, older.getAbsolutePath()));
        assertEquals(newer, GameFileScanner.selectGame(files, "missing"));
        assertNull(GameFileScanner.selectGame(Collections.emptyList(), null));
    }

    @Test
    public void recognizesGamePackagesWithoutTreatingSavesAndDlcAsGames() throws IOException {
        final File arcade = writePackage("Arcade", "LIVE", 0xD0000);
        final File demo = writePackage("demo.stfs", "PIRS", 0x80000);
        final File title = writePackage("title.con", "CON ", 0xA0000);
        assertTrue(GameFileScanner.isGameFile(arcade));
        assertTrue(GameFileScanner.isGameFile(demo));
        assertTrue(GameFileScanner.isGameFile(title));
        assertFalse(GameFileScanner.isGameFile(writePackage("save", "CON ", 1)));
        assertFalse(GameFileScanner.isGameFile(writePackage("dlc", "LIVE", 2)));
        assertFalse(GameFileScanner.isGameFile(writePackage("junk", "XBOX", 0xD0000)));
        assertFalse(GameFileScanner.isGameFile(writePackage("incomplete.part", "LIVE", 0xD0000)));
        assertFalse(GameFileScanner.isGameFile(touch(new File(tempRoot, "truncated"), 1000L)));
        final File backup = new File(tempRoot, "diagnostic_save");
        assertTrue(backup.mkdir());
        gameFile(new File(backup, "not-a-game.iso"), 5000L);
        assertEquals(3, GameFileScanner.findGames(Collections.singletonList(tempRoot)).size());
    }

    @Test
    public void scansSharedConsoleContentOnlyInsideTheGameLibrary() throws IOException {
        final File games = new File(tempRoot, "games");
        final String shared = "Content/0000000000000000/12345678/000D0000/";
        final String profile = "games/Content/123456789ABCDEF0/12345678/000D0000/";
        for (String dir : Arrays.asList(shared, "games/" + shared, profile, "games/diagnostic_save/")) {
            assertTrue(new File(tempRoot, dir).mkdirs());
            writePackage(dir + "Arcade", "LIVE", 0xD0000);
        }
        final File game = new File(games, shared + "Arcade");
        assertEquals(Collections.singletonList(game),
                GameFileScanner.findGames(Arrays.asList(tempRoot, games)));
        assertEquals(Collections.singletonList(game),
                GameFileScanner.findGames(Collections.singletonList(games)));
    }

    @Test
    public void gamesOnDemandRequireCompanionFiles() throws IOException {
        final File game = writePackage("GoD", "LIVE", 0x7000);
        try (RandomAccessFile header = new RandomAccessFile(game, "rw")) {
            header.seek(0x39D);
            header.writeInt(2);
            header.writeLong(0);
            header.writeInt(1);
        }
        assertFalse(GameFileScanner.isGameFile(game));
        final File folder = new File(tempRoot, "GoD.data");
        assertTrue(folder.mkdir());
        touch(new File(folder, ".nomedia"), 1000L);
        final File first = touch(new File(folder, "Data0000"), 1000L);
        assertFalse(GameFileScanner.isGameFile(game));
        final File second = touch(new File(folder, "Data0001"), 2000L);
        assertFalse(GameFileScanner.isGameFile(game));
        for (File part : Arrays.asList(first, second)) {
            try (RandomAccessFile data = new RandomAccessFile(part, "rw")) {
                data.setLength(0x3000);
            }
        }
        assertEquals(Collections.singletonList(game),
                GameFileScanner.findGames(Collections.singletonList(tempRoot)));
    }

    @Test
    public void validatesDiscPartitionsAndBoundsAtScanAndImport() throws IOException {
        final File invalid = touch(new File(tempRoot, "truncated.iso"), 2000L);
        assertFalse(GameFileScanner.isGameFile(invalid));
        try (RandomAccessFile image = new RandomAccessFile(invalid, "rw")) {
            image.writeBytes("junk");
        }
        assertThrows(IOException.class, () -> GameFileScanner.finishImport(
                invalid, new File(tempRoot, "fake.xiso")));
        final File image = new File(tempRoot, "staging.part");
        writeDisc(image, 0x0FD90000);
        final File dest = new File(tempRoot, "partition.xiso");
        GameFileScanner.finishImport(image, dest);
        assertTrue(GameFileScanner.isGameFile(dest));
        try (RandomAccessFile truncated = new RandomAccessFile(dest, "rw")) {
            truncated.setLength(truncated.length() - 1);
        }
        assertFalse(GameFileScanner.isGameFile(dest));
    }

    @Test
    public void rejectsBadExecutableHeadersAndPatches() throws IOException {
        final File xex = gameFile(new File(tempRoot, "test.xex"), 1000L);
        for (int flag : new int[]{8, 16, 32, 64}) {
            try (RandomAccessFile file = new RandomAccessFile(xex, "rw")) {
                file.seek(4);
                file.writeInt(flag);
            }
            assertFalse(GameFileScanner.isGameFile(xex));
        }
        try (RandomAccessFile file = new RandomAccessFile(xex, "rw")) {
            file.writeBytes("XEX1");
            file.writeInt(1);
        }
        assertTrue(GameFileScanner.isGameFile(xex));
        try (RandomAccessFile file = new RandomAccessFile(xex, "rw")) {
            file.seek(0x14);
            file.writeInt(-1);
        }
        assertFalse(GameFileScanner.isGameFile(xex));
        try (RandomAccessFile file = new RandomAccessFile(xex, "rw")) {
            file.setLength(8);
        }
        assertFalse(GameFileScanner.isGameFile(xex));
    }

    @Test
    public void rejectsTruncatedOrWrongVersionArchives() throws IOException {
        final File zar = gameFile(new File(tempRoot, "game.zar"), 1000L);
        try (RandomAccessFile file = new RandomAccessFile(zar, "rw")) {
            file.seek(file.length() - 8);
            file.writeInt(0);
        }
        assertFalse(GameFileScanner.isGameFile(zar));
        try (RandomAccessFile file = new RandomAccessFile(zar, "rw")) {
            file.seek(file.length() - 16);
            file.writeLong(file.length() + 17);
            file.writeInt(0x61BF3A01);
        }
        assertFalse(GameFileScanner.isGameFile(zar));
        assertThrows(IOException.class, () -> GameFileScanner.finishImport(
                zar, new File(tempRoot, "copy.zar")));
    }

    @Test
    public void importingPreservesPackageNameAndExistingGame() throws IOException {
        final File temp = writePackage("copy.part", "LIVE", 0xD0000);
        final File destination = GameFileScanner.importDestination(tempRoot, "../../Arcade");
        assertEquals(new File(tempRoot, "Arcade"), destination);
        GameFileScanner.finishImport(temp, destination);
        assertTrue(GameFileScanner.isGameFile(destination));
        assertFalse(temp.exists());
        final File collision = writePackage("collision.part", "LIVE", 0x80000);
        assertThrows(IOException.class, () -> GameFileScanner.finishImport(collision, destination));
        assertTrue(collision.exists());
        try (RandomAccessFile oldGame = new RandomAccessFile(destination, "r")) {
            oldGame.seek(0x344);
            assertEquals(0xD0000, oldGame.readInt());
        }
        final File bad = writePackage("save.part", "CON ", 1);
        final File save = new File(tempRoot, "save");
        assertThrows(IOException.class, () -> GameFileScanner.finishImport(bad, save));
        assertFalse(save.exists());
        assertThrows(IOException.class, () -> GameFileScanner.importDestination(tempRoot, ".."));
    }

    private File writePackage(final String name, final String magic, final int type) throws IOException {
        final File path = new File(tempRoot, name);
        try (RandomAccessFile file = new RandomAccessFile(path, "rw")) {
            file.setLength(0xA000);
            file.writeBytes(magic);
            file.seek(0x344);
            file.writeInt(type);
        }
        return path;
    }

    private static void writeDisc(final File path, final long offset) throws IOException {
        try (RandomAccessFile image = new RandomAccessFile(path, "rw")) {
            image.setLength(offset + 35 * 2048);
            image.seek(offset + 32 * 2048);
            image.writeBytes("MICROSOFT*XBOX*MEDIA");
            image.writeInt(Integer.reverseBytes(34));
            image.writeInt(Integer.reverseBytes(2048));
        }
    }

    private static File gameFile(final File path, final long modifiedTime) throws IOException {
        final String name = path.getName().toLowerCase(Locale.ROOT);
        if (name.endsWith(".iso")) {
            writeDisc(path, 0);
        } else if (name.endsWith(".xex")) {
            try (RandomAccessFile xex = new RandomAccessFile(path, "rw")) {
                xex.setLength(0x2000);
                xex.writeBytes("XEX2");
                xex.writeInt(1);
                xex.writeInt(0x1000);
                xex.writeInt(0);
                xex.writeInt(0x100);
                xex.writeInt(1);
            }
        } else if (name.endsWith(".zar")) {
            try (RandomAccessFile archive = new RandomAccessFile(path, "rw")) {
                archive.setLength(256);
                archive.seek(240);
                archive.writeLong(256);
                archive.writeInt(0x61BF3A01);
                archive.writeInt(0x169F52D6);
            }
        }
        assertTrue(path.setLastModified(modifiedTime));
        return path;
    }

    private static File touch(final File file, final long modifiedTime) throws IOException {
        assertTrue(file.createNewFile());
        assertTrue(file.setLastModified(modifiedTime));
        return file;
    }

    private static void deleteRecursively(final File file) {
        if (file == null || !file.exists()) {
            return;
        }
        if (file.isDirectory()) {
            final File[] children = file.listFiles();
            if (children != null) {
                for (final File child : children) {
                    deleteRecursively(child);
                }
            }
        }
        file.delete();
    }
}
