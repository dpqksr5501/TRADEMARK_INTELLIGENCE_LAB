<?php
declare(strict_types=1);

use MongoDB\Driver\Exception\BulkWriteException;
use MongoDB\Driver\Exception\Exception as MongoException;

require __DIR__ . '/../src/TrademarkStore.php';

const SESSION_COOKIE_NAME = 'TIL_LAB_SESSION';

function settings(string $name): string
{
    $value = getenv($name);
    if ($value === false || $value === '') {
        throw new RuntimeException('Required setting missing: ' . $name);
    }
    return $value;
}

function jsonResponse(array $body, int $status = 200): never
{
    http_response_code($status);
    header('Content-Type: application/json; charset=utf-8');
    echo json_encode($body, JSON_UNESCAPED_UNICODE | JSON_THROW_ON_ERROR);
    exit;
}

function field(string $name): string
{
    $value = $_POST[$name] ?? '';
    return is_string($value) ? $value : '';
}

function escape(string $value): string
{
    return htmlspecialchars($value, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
}

function redirectHome(): never
{
    header('Location: /', true, 303);
    exit;
}

function formError(string $message, int $status, ?string $jsonMessage = null): string
{
    if (!str_contains($_SERVER['HTTP_ACCEPT'] ?? '', 'text/html')) {
        jsonResponse(['error' => $jsonMessage ?? $message], $status);
    }
    http_response_code($status);
    return $message;
}

$loginError = null;
$registrationError = null;
$draftCode = '';
$draftName = '';

try {
    $path = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH);
    $method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
    $assets = ['/style.css', '/lab.js', '/lab-search.js', '/lab-review.js', '/lab-objects.js',
               '/lab-editor.js', '/lab-shapes.js', '/inspection.webp', '/bikepolo.jpg', '/mono-demo.png', '/shape-study.webp'];
    if (PHP_SAPI === 'cli-server' && in_array($path, $assets, true) && in_array($method, ['GET', 'HEAD'], true)) {
        return false;
    }
    $backend = settings('LAB_BACKEND');
    header('X-Lab-Backend: ' . $backend);
    header('X-Content-Type-Options: nosniff');
    header('Cache-Control: no-store');
    header("Content-Security-Policy: default-src 'none'; style-src 'self'; form-action 'self'; frame-ancestors 'none'");

    $store = new TrademarkStore(settings('LAB_MONGODB_URI'), settings('LAB_DB_NAME'));
    if ($path === '/health' && $method === 'GET') {
        $store->ping();
        jsonResponse(['status' => 'ready', 'backend' => $backend]);
    }

    $sessionCheck = $path === '/_lab/session-check' && $method === 'GET';
    if ($sessionCheck) {
        $gatewayToken = $_SERVER['HTTP_X_LAB_GATEWAY_TOKEN'] ?? '';
        if (!hash_equals(settings('LAB_GATEWAY_TOKEN'), $gatewayToken)) {
            jsonResponse(['error' => 'Not found.'], 404);
        }
        if (!isset($_COOKIE[SESSION_COOKIE_NAME])) {
            http_response_code(401);
            exit;
        }
    }

    $sessionStarted = session_start([
        'name' => SESSION_COOKIE_NAME,
        'save_path' => settings('LAB_SESSION_DIR'),
        'use_strict_mode' => true,
        'use_only_cookies' => true,
        'cookie_httponly' => true,
        'cookie_samesite' => 'Strict',
        'cookie_path' => '/',
        'cache_limiter' => 'nocache',
        'read_and_close' => $sessionCheck,
    ]);
    if (!$sessionStarted) {
        throw new RuntimeException('Could not open the local session store.');
    }
    $signedIn = ($_SESSION['signed_in'] ?? false) === true;
    if ($sessionCheck) {
        if ($signedIn) {
            $actor = hash_hmac('sha256', session_id(), settings('LAB_GATEWAY_TOKEN'));
            header('X-Lab-Actor: ' . substr($actor, 0, 24));
            header('X-Lab-Session-Csrf: ' . $_SESSION['csrf']);
        }
        http_response_code($signedIn ? 204 : 401);
        exit;
    }
    $_SESSION['csrf'] ??= bin2hex(random_bytes(32));
    $token = $_SESSION['csrf'];

    if ($path === '/login' && $method === 'POST') {
        if (!hash_equals($token, field('csrf'))) {
            $loginError = formError('로그인 화면이 만료되었습니다. 다시 시도해 주세요.', 403, 'Invalid form token.');
        } elseif (!hash_equals(settings('LAB_ADMIN_PASSWORD'), field('password'))) {
            $loginError = formError('비밀번호가 일치하지 않습니다. 현재 서버의 비밀번호 파일을 확인하세요.',
                401, 'Invalid password.');
        } else {
            session_regenerate_id(true);
            $_SESSION['signed_in'] = true;
            $_SESSION['csrf'] = bin2hex(random_bytes(32));
            if (getenv('LAB_EXTENDED') === '1' && field('destination') === 'workspace') {
                header('Location: /lab', true, 303);
                exit;
            }
            redirectHome();
        }
    }

    if ($path === '/api/trademarks' && $method === 'GET') {
        if (!$signedIn) {
            jsonResponse(['error' => 'Sign in first.'], 401);
        }
        session_write_close();
        jsonResponse(['trademarks' => $store->list()]);
    }

    if ($path === '/trademarks' && $method === 'POST') {
        if (!$signedIn) {
            jsonResponse(['error' => 'Sign in first.'], 401);
        }
        $draftCode = strtoupper(trim(field('code')));
        $draftName = trim(field('name'));
        if (!hash_equals($token, field('csrf'))) {
            $registrationError = formError('등록 화면이 만료되었습니다. 다시 시도해 주세요.', 403, 'Invalid form token.');
        } elseif (!preg_match('/\A[A-Z0-9][A-Z0-9-]{0,31}\z/', $draftCode)
            || !preg_match('/\A[^\p{C}]{1,100}\z/u', $draftName)) {
            $registrationError = formError('코드와 1~100자의 상표 이름을 입력하세요.', 422, 'Enter a sample code and a name of 1 to 100 characters.');
        } else {
            session_write_close();
            try {
                $store->register($draftCode, $draftName);
            } catch (BulkWriteException $exception) {
                foreach ($exception->getWriteResult()->getWriteErrors() as $error) {
                    if ($error->getCode() === 11000) {
                        $registrationError = formError('이미 등록된 코드입니다.', 409, 'That sample code already exists.');
                        break;
                    }
                }
                if ($registrationError === null) {
                    throw $exception;
                }
            }
            if ($registrationError === null) {
                redirectHome();
            }
        }
    }

    $extended = getenv('LAB_EXTENDED') === '1';
    if ($path === '/lab' && $method === 'GET' && $extended) {
        if (!$signedIn) {
            redirectHome();
        }
        session_write_close();
        $ws = str_replace('http://', 'ws://', settings('LAB_ORIGIN'));
        header("Content-Security-Policy: default-src 'none'; img-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self' $ws; form-action 'self'; frame-ancestors 'none'");
        header('Content-Type: text/html; charset=utf-8');
        echo str_replace('@LAB_CSRF@', escape($token), file_get_contents(__DIR__ . '/lab.html'));
        exit;
    }

    if (($path !== '/' || $method !== 'GET') && $loginError === null && $registrationError === null) {
        jsonResponse(['error' => 'Not found.'], 404);
    }
    if (session_status() === PHP_SESSION_ACTIVE) {
        session_write_close();
    }
    $records = $signedIn ? $store->list() : [];
} catch (MongoException $exception) {
    error_log('MongoDB request failed: ' . $exception::class);
    jsonResponse(['error' => 'Database unavailable.'], 503);
} catch (Throwable $exception) {
    error_log('Lab request failed: ' . $exception::class);
    jsonResponse(['error' => 'Application unavailable.'], 500);
}
header('Content-Type: text/html; charset=utf-8');
if ((!$signedIn || $loginError !== null) && $extended) {
    header("Content-Security-Policy: default-src 'none'; style-src 'self'; img-src 'self'; form-action 'self'; frame-ancestors 'none'");
}
?>
<!doctype html>
<html lang="ko">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="theme-color" content="#142a2b">
    <title>상표 등록부 · Trademark Intelligence Lab</title>
    <link rel="stylesheet" href="/style.css">
</head>
<body>
<header class="app-bar">
    <a class="wordmark" href="/"><span class="brand-icon" aria-hidden="true"></span>Trademark Intelligence Lab</a>
    <?php if ($signedIn && $extended): ?>
        <nav aria-label="작업 메뉴">
            <a href="/lab">홈</a>
            <a href="/lab#shapes">도형 분석</a>
            <a href="/lab#objects">사진 분석</a>
            <a href="/lab#search">상표 검색</a>
            <a href="/lab#editor">편집</a>
            <a href="/lab#review">공동 검토</a>
            <a href="/" aria-current="page">등록부</a>
        </nav>
    <?php endif; ?>
</header>
<?php if (!$signedIn || $loginError !== null): ?>
    <main class="sign-in-layout<?= $extended ? '' : ' sign-in-solo' ?>">
        <div class="sign-in-body">
            <h1>분석실 로그인</h1>
            <p>이 로컬 환경의 비밀번호는 서버 실행 시 생성되는 <code>lab-password.txt</code>에 있습니다.</p>
            <?php if ($loginError !== null): ?>
                <div id="login-error" class="form-error" role="alert"><?= escape($loginError) ?></div>
            <?php endif; ?>
            <form method="post" action="/login">
                <?php if ($extended): ?><input type="hidden" name="destination" value="workspace"><?php endif; ?>
                <input type="hidden" name="csrf" value="<?= escape($token) ?>">
                <label>로컬 비밀번호 <input name="password" type="password" required autocomplete="current-password"<?= $loginError !== null ? ' aria-invalid="true" aria-describedby="login-error" autofocus' : '' ?>></label>
                <div class="button-row"><button type="submit">로그인</button></div>
            </form>
        </div>
        <?php if ($extended): ?>
            <img class="sign-in-image" src="/inspection.webp" width="1000" height="1250" alt="">
        <?php endif; ?>
    </main>
<?php else: ?>
    <main class="registry-content">
        <header class="registry-heading">
            <h1>상표 등록부</h1>
            <p>사용 중인 서버 <strong><?= escape($backend) ?></strong></p>
        </header>
        <?php if ($extended): ?>
            <div class="button-row"><a class="button" href="/lab">분석 홈 열기</a></div>
        <?php endif; ?>
        <section class="panel">
            <h2>상표 등록</h2>
            <?php if ($registrationError !== null): ?>
                <div id="registration-error" class="form-error" role="alert"><?= escape($registrationError) ?></div>
            <?php endif; ?>
            <form class="field-row" method="post" action="/trademarks">
                <input type="hidden" name="csrf" value="<?= escape($token) ?>">
                <label>등록 코드 <input name="code" maxlength="32" placeholder="LAB-001" value="<?= escape($draftCode) ?>"<?= $registrationError !== null ? ' aria-describedby="registration-error" autofocus' : '' ?> required></label>
                <label>상표 이름 <input name="name" maxlength="100" value="<?= escape($draftName) ?>"<?= $registrationError !== null ? ' aria-describedby="registration-error"' : '' ?> required></label>
                <button type="submit">등록하기</button>
            </form>
        </section>
        <section class="panel">
            <h2>등록한 상표</h2>
            <?php if ($records === []): ?>
                <p>아직 등록한 상표가 없습니다.</p>
            <?php else: ?>
                <table class="registry-table">
                    <thead><tr><th scope="col">코드</th><th scope="col">이름</th></tr></thead>
                    <tbody>
                    <?php foreach ($records as $record): ?>
                        <tr><td><?= escape($record['code']) ?></td><td><?php if ($extended): ?><a href="/lab#editor?code=<?= rawurlencode($record['code']) ?>"><?= escape($record['name']) ?> 편집</a><?php else: ?><?= escape($record['name']) ?><?php endif; ?></td></tr>
                    <?php endforeach; ?>
                    </tbody>
                </table>
            <?php endif; ?>
        </section>
    </main>
<?php endif; ?>
</body>
</html>
