package jp.xenios.emulator;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

final class GameFileScanner {
    // Same partition candidates and sector-32 signature as vfs/gdfx_util.h.
    private static final long[] PARTITION_OFFSETS = {0, 0xFB20, 0x20600, 0x02080000, 0x0FD90000};
    private static final byte[] DISC_MAGIC = "MICROSOFT*XBOX*MEDIA".getBytes(StandardCharsets.US_ASCII);
    private static final String[] SKIPPED_DIRECTORY_NAMES = {
        "cache", "cache0", "cache1", "code_cache", "content", "diagnostics",
        "diagnostic_save", "gpu_drivers", "modules", "shaders", "titles", "traces", "update_empty"
    };
    private static final int MAX_SCAN_DEPTH = 8;

    private GameFileScanner() {}

    static File findNewestGame(final List<File> roots) {
        return selectGame(findGames(roots), null);
    }

    static File selectGame(final List<File> games, final String rememberedPath) {
        for (final File game : games) {
            if (game.getAbsolutePath().equals(rememberedPath)) {
                return game;
            }
        }
        return games.isEmpty() ? null : games.get(0);
    }

    static List<File> findGames(final List<File> roots) {
        final List<File> candidates = new ArrayList<>();
        final Set<String> visitedDirectories = new HashSet<>();
        for (final File root : roots) {
            collectGameFiles(root, candidates, visitedDirectories, 0, false);
        }
        Collections.sort(candidates, new Comparator<File>() {
            @Override
            public int compare(final File left, final File right) {
                final int modifiedCompare = Long.compare(right.lastModified(), left.lastModified());
                if (modifiedCompare != 0) {
                    return modifiedCompare;
                }
                return left.getAbsolutePath().compareToIgnoreCase(right.getAbsolutePath());
            }
        });
        return candidates;
    }

    static boolean isReadableFile(final File file) {
        try {
            return file.isFile() && file.canRead();
        } catch (SecurityException e) {
            return false;
        }
    }

    static boolean isGameFile(final File file) {
        return isGameFile(file, file);
    }

    // Use the final name for a staged import. Check just the container headers
    // here. The native loader still mounts the filesystem and loads the title.
    private static boolean isGameFile(final File file, final File destination) {
        final String lowerName = destination.getName().toLowerCase(Locale.ROOT);
        if (!isReadableFile(file)) {
            return false;
        }
        if (lowerName.endsWith(".xex")) {
            return isTitleExecutable(file);
        }
        if (lowerName.endsWith(".iso") || lowerName.endsWith(".xiso")) {
            return isDiscImage(file);
        }
        if (lowerName.endsWith(".zar")) {
            return isDiscArchive(file);
        }
        return isPackageName(lowerName) && isGamePackage(file, destination);
    }

    private static boolean isDiscImage(final File file) {
        try (RandomAccessFile input = new RandomAccessFile(file, "r")) {
            final long size = input.length();
            final byte[] signature = new byte[DISC_MAGIC.length];
            for (long partition : PARTITION_OFFSETS) {
                final long descriptor = partition + 32 * 2048;
                if (descriptor + 28 > size) {
                    break;
                }
                input.seek(descriptor);
                input.readFully(signature);
                if (Arrays.equals(signature, DISC_MAGIC)) {
                    final long sector = Integer.reverseBytes(input.readInt()) & 0xFFFFFFFFL;
                    final int length = Integer.reverseBytes(input.readInt());
                    if (length >= 15 && length <= 32 * 1024 * 1024
                            && partition + sector * 2048 + length <= size) {
                        return true;
                    }
                }
            }
        } catch (IOException e) {
            return false;
        }
        return false;
    }

    private static boolean isDiscArchive(final File file) {
        // Last three big-endian fields of _ZARCHIVE::Footer.
        try (RandomAccessFile input = new RandomAccessFile(file, "r")) {
            final long size = input.length();
            if (size <= 144) {
                return false;
            }
            input.seek(size - 16);
            return input.readLong() == size && input.readInt() == 0x61BF3A01
                    && input.readInt() == 0x169F52D6;
        } catch (IOException e) {
            return false;
        }
    }

    private static boolean isTitleExecutable(final File file) {
        try (RandomAccessFile input = new RandomAccessFile(file, "r")) {
            final int magic = input.readInt();
            // XEX1 / XEX2 followed by xex2_module_flags. Do not launch a DLL or patch.
            if ((magic != 0x58455831 && magic != 0x58455832) || (input.readInt() & 0x78) != 0) {
                return false;
            }
            final long headerSize = input.readInt() & 0xFFFFFFFFL;
            input.seek(0x10);
            final long securityOffset = input.readInt() & 0xFFFFFFFFL;
            final long headerCount = input.readInt() & 0xFFFFFFFFL;
            return headerSize >= 32 && headerSize <= input.length()
                    && securityOffset >= 24 && securityOffset < headerSize
                    && 24 + headerCount * 8 <= headerSize;
        } catch (IOException e) {
            return false;
        }
    }

    private static boolean isPackageName(final String name) {
        return !name.contains(".") || name.endsWith(".stfs") || name.endsWith(".live")
                || name.endsWith(".con") || name.endsWith(".pirs") || name.endsWith(".xcp")
                || name.endsWith(".xbla") || name.endsWith(".god");
    }

    // Match XContentContainerHeader and XContentType in stfs_xbox.h and xbox.h.
    // Saves, DLC and profiles use the same container signatures as games.
    private static boolean isGamePackage(final File file, final File destination) {
        if (file.length() < 0x971A) {
            return false;
        }
        try (RandomAccessFile input = new RandomAccessFile(file, "r")) {
            final int magic = input.readInt();
            if (magic != 0x434F4E20 && magic != 0x4C495645 && magic != 0x50495253) {
                return false;
            }
            input.seek(0x344);
            final int type = input.readInt();
            if (type != 0x4000 && type != 0x7000 && type != 0x80000
                    && type != 0xA0000 && type != 0xD0000) {
                return false;
            }
            input.seek(0x39D);
            final int fragments = input.readInt();
            input.skipBytes(8);
            final int volume = input.readInt();
            if (volume == 0) {
                return true;
            }
            if (volume != 1 || fragments <= 0) {
                return false;
            }
            final File[] parts = new File(destination.getPath() + ".data")
                    .listFiles((dir, name) -> !name.startsWith("."));
            if (parts == null || parts.length != fragments) {
                return false;
            }
            for (File part : parts) {
                if (!isReadableFile(part) || part.length() == 0) {
                    return false;
                }
            }
            return true;
        } catch (IOException | SecurityException e) {
            return false;
        }
    }

    static File importDestination(final File directory, final String displayName) throws IOException {
        final String name = displayName == null || displayName.trim().isEmpty()
                ? "imported-game" : new File(displayName.replace('\\', '/')).getName().trim();
        if (name.isEmpty() || name.equals(".") || name.equals("..") || name.startsWith(".")) {
            throw new IOException("Invalid game file name.");
        }
        final File destination = new File(directory, name);
        if (destination.exists()) {
            throw new IOException("Already installed. Choose the existing game or rename the file.");
        }
        return destination;
    }

    static synchronized void finishImport(final File temp, final File destination) throws IOException {
        if (!isGameFile(temp, destination)) {
            throw new IOException("Unsupported or incomplete game. Copy multi-file games with "
                    + "their companion folders into the games directory.");
        }
        // A second activity may have finished copying while this import ran.
        // Serialize the final check and rename, without deleting existing files.
        if (destination.exists()) {
            throw new IOException("A game with this name already exists.");
        }
        if (!temp.renameTo(destination)) {
            throw new IOException("Could not finish copying " + destination.getName());
        }
    }

    private static void collectGameFiles(
            final File root,
            final List<File> results,
            final Set<String> visitedDirectories,
            final int depth,
            final boolean insideGames) {
        if (root == null || depth > MAX_SCAN_DEPTH || !root.exists() || !root.isDirectory()) {
            return;
        }
        final String canonicalPath = canonicalPath(root);
        if (!visitedDirectories.add(canonicalPath)) {
            return;
        }
        final File[] children = root.listFiles();
        if (children == null) {
            return;
        }
        final boolean gameLibrary = insideGames || "games".equalsIgnoreCase(root.getName());
        for (final File child : children) {
            if (child.isDirectory()) {
                if (gameLibrary && "content".equalsIgnoreCase(child.getName())) {
                    // A copied console library contains public packages here. Leave
                    // profile trees and the emulator's own content directory alone.
                    collectGameFiles(new File(child, "0000000000000000"), results,
                            visitedDirectories, depth + 2, true);
                } else if (!isSkippedDirectory(child)) {
                    collectGameFiles(child, results, visitedDirectories, depth + 1, gameLibrary);
                }
            } else if (isGameFile(child)) {
                results.add(child);
            }
        }
    }

    private static boolean isSkippedDirectory(final File directory) {
        final String name = directory.getName().toLowerCase(Locale.ROOT);
        if (name.endsWith(".data")) {
            return true;
        }
        for (final String skippedName : SKIPPED_DIRECTORY_NAMES) {
            if (name.equals(skippedName)) {
                return true;
            }
        }
        return false;
    }

    private static String canonicalPath(final File file) {
        try {
            return file.getCanonicalPath();
        } catch (final IOException e) {
            return file.getAbsolutePath();
        }
    }
}
